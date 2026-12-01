"""Two-process RMA test — server side.

Engine A generates (registering finished blocks with the RMA engine), then
registers a known-pattern host buffer, dumps the metas to a file, and stays
alive to serve remote reads.
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.config.kv_transfer import KVTransferConfig  # noqa: E402
from vllm.distributed.kv_transfer import get_kv_transfer_group  # noqa: E402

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
    ["The capital of France is", "Machine learning is"],
    SamplingParams(max_tokens=16, temperature=0, ignore_eos=True),
    use_tqdm=False,
)
llm.generate(
    ["The theory of relativity"],
    SamplingParams(max_tokens=8, temperature=0, ignore_eos=True),
    use_tqdm=False,
)

client = get_kv_transfer_group()._client
count = client.registered_block_count()
print("registered_blocks:", count, flush=True)
assert count > 0

# Known-pattern host buffer registered under a synthetic block id.
size = 65536
pattern = (torch.arange(size, dtype=torch.uint8) % 251)
src = torch.empty(size, dtype=torch.uint8).pin_memory()
src.copy_(pattern)
meta999 = client.register_kv_block(
    block_id=999, vaddr=src.data_ptr(), size_bytes=size, gpu_device_id=0
)

# Checksum of the engine-saved block 1 from the layer-0 byte cache.
block1_meta = client.get_block_meta(1)
state = (
    llm.llm_engine.engine_core.engine_core.model_executor
    .driver_worker.model_runner.psp_kv_state
)
k_cache = state.layer_caches[0][1][0]
buf_base = int(k_cache.data_ptr())
offset = block1_meta.vaddr - buf_base
block1_bytes = k_cache[offset : offset + block1_meta.size_bytes].cpu()
block1_sum = int(block1_bytes.to(torch.int64).sum().item())

out = {
    "peer_addr": "127.0.0.1:19002",
    "block999": {
        "vaddr": meta999.vaddr,
        "rkey": meta999.rkey,
        "size": size,
    },
    "block1": {
        "vaddr": block1_meta.vaddr,
        "rkey": block1_meta.rkey,
        "size": block1_meta.size_bytes,
        "checksum": block1_sum,
    },
}
with open("/tmp/virthub_meta.json", "w") as f:
    json.dump(out, f)
print("META_DUMPED", flush=True)
time.sleep(180)
print("SERVER_DONE", flush=True)
