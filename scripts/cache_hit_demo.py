"""Automatic cache-hit demo: engine A saves its finished blocks; engine B
(same process) generates the same prompt and must match + load + produce
the same greedy continuation."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.config.kv_transfer import KVTransferConfig  # noqa: E402


def build() -> LLM:
    return LLM(
        model="Qwen/Qwen3-0.6B",
        attention_backend="PSP_KV",
        block_size=128,
        enforce_eager=True,
        max_model_len=256,
        gpu_memory_utilization=0.5,
        dtype="float16",
        kv_transfer_config=KVTransferConfig(
            kv_connector="virthub", kv_role="kv_both"
        ),
        enable_prefix_caching=False,
    )


PROMPT = (
    "The history of the printing press begins in the fifteenth century. "
    "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
    "around the year 1440, an invention that transformed Europe. His "
    "forty-two-line Bible, completed by 1455, demonstrated the power of "
    "mass production for books and ideas. Within fifty years, printing "
    "shops spread across the continent, and the number of books grew from "
    "thousands to millions. "
    "Scholars could finally compare editions, merchants shared contracts, "
    "and the scientific revolution accelerated as discoveries circulated "
    "in printed form. The cost of knowledge fell sharply, literacy spread, "
    "and the foundations of the modern information age were laid by the "
    "humble printing press and the craftsmen who perfected it over decades "
    "of patient experimentation and commercial competition."
)
PARAMS = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)

engine_a = build()
out_a = engine_a.generate([PROMPT], PARAMS, use_tqdm=False)
# Second generation: the first batch's finished blocks ride the save plan.
engine_a.generate([PROMPT], PARAMS, use_tqdm=False)
text_a = out_a[0].outputs[0].text.strip()
print("A:", text_a, flush=True)
# Keep engine A alive: its RMA regions serve engine B's loads.

engine_b = build()
out_b = engine_b.generate([PROMPT], PARAMS, use_tqdm=False)
text_b = out_b[0].outputs[0].text.strip()
print("B:", text_b, flush=True)

# Verify the loaded prefix bytes: A's block 0 vs B's block 0, layer 0.
state_a = (
    engine_a.llm_engine.engine_core.engine_core.model_executor
    .driver_worker.model_runner.psp_kv_state
)
state_b = (
    engine_b.llm_engine.engine_core.engine_core.model_executor
    .driver_worker.model_runner.psp_kv_state
)
k_a = state_a.layer_caches[0][1][0]
k_b = state_b.layer_caches[0][1][0]
block_bytes = state_a.block_sizes_cpu[0].item()
b0_a = k_a[:block_bytes].cpu()
b0_b = k_b[:block_bytes].cpu()
block0_equal = bool((b0_a == b0_b).all().item())
print("BLOCK0_BYTES_EQUAL:", block0_equal, flush=True)
print("CACHE_HIT_OUTPUTS_MATCH:", text_a == text_b, flush=True)
