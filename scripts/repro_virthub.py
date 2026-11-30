"""Reproduce the virthub kv-connector crash in-process (single-process V1)."""
import os
import sys
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

from vllm import LLM  # noqa: E402
from vllm.config.kv_transfer import KVTransferConfig  # noqa: E402

try:
    llm = LLM(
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
    print("ENGINE_UP_OK", flush=True)
except Exception:
    traceback.print_exc()
    print("ENGINE_UP_FAILED", flush=True)
