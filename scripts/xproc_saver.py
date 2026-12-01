"""Cross-process demo — saver: engine A finishes requests whose blocks are
pushed (bytes included) into the daemon's registry."""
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

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="PSP_KV",
    block_size=128,
    enforce_eager=True,
    max_model_len=256,
    gpu_memory_utilization=0.5,
    dtype="float16",
    kv_transfer_config=KVTransferConfig(kv_connector="virthub", kv_role="kv_both"),
    enable_prefix_caching=False,
)
llm.generate([PROMPT], SamplingParams(max_tokens=12, temperature=0, ignore_eos=True), use_tqdm=False)
# Second generation: the first batch's finished blocks ride the save plan.
llm.generate([PROMPT], SamplingParams(max_tokens=12, temperature=0, ignore_eos=True), use_tqdm=False)
print("SAVER_DONE", flush=True)
