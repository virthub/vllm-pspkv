"""Probe the virthub connector's transfer activity after a generation."""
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
from vllm.distributed.kv_transfer import (  # noqa: E402
    get_kv_transfer_group,
    has_kv_transfer_group,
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
llm.generate(
    ["The capital of France is"],
    SamplingParams(max_tokens=8, temperature=0),
    use_tqdm=False,
)
print("has_group:", has_kv_transfer_group(), flush=True)
if has_kv_transfer_group():
    conn = get_kv_transfer_group()
    print("connector:", type(conn).__name__, flush=True)
    for attr in ("get_finished_count",):
        v = getattr(conn, attr, None)
        if callable(v):
            try:
                print(attr, "=", v(), flush=True)
            except Exception as e:  # noqa: BLE001
                print(attr, "call failed:", e, flush=True)
    bm = getattr(conn, "block_map", None)
    print("block_map entries:", len(bm) if bm is not None else None, flush=True)
    client = getattr(conn, "_client", None)
    print("client type:", type(client).__name__, flush=True)
