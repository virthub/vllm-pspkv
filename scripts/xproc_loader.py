"""Cross-process demo — loader: a fresh engine process matches the prompt
against the daemon registry and pulls the blocks back, then verifies its
cache bytes equal the daemon's stored payload."""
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
from vllm.distributed.kv_transfer.kv_connector.v1.virthub_connector import (  # noqa: E402
    _prompt_hash,
    _registry_get,
    _registry_peek,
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

token_ids = llm.llm_engine.get_tokenizer().encode(PROMPT)
prefix_hash = _prompt_hash(token_ids, 128)
layers, blocks = _registry_peek(prefix_hash)
print(f"REGISTRY_BEFORE layers={layers} blocks={blocks}", flush=True)

out = llm.generate(
    [PROMPT],
    SamplingParams(max_tokens=12, temperature=0, ignore_eos=True),
    use_tqdm=False,
)
print("LOADER_GENERATED", flush=True)

# Verify: the engine's layer-0 cache block bytes vs the daemon's payload.
payloads = _registry_get(prefix_hash)
payload0 = payloads.get(0)
if payload0 is None:
    print("XPROC_FAILED: no layer-0 payload", flush=True)
    sys.exit(1)
state = (
    llm.llm_engine.engine_core.engine_core.model_executor
    .driver_worker.model_runner.psp_kv_state
)
k_cache = state.layer_caches[0][1][0]
bo = state.block_offsets_cpu
if bo.dim() == 3:
    first_base = int(bo[0, 0, 0].item())
else:
    first_base = int(bo[0].item())
engine_bytes = k_cache[first_base : first_base + len(payload0)].cpu().numpy().tobytes()
equal = engine_bytes == payload0
print("XPROC_BLOCK0_BYTES_EQUAL:", equal, flush=True)
print("XPROC_OK" if equal else "XPROC_MISMATCH", flush=True)
