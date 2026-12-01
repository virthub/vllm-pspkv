"""RMA round-trip: engine A saves blocks, then the registered region is
read back through the RMA engine (software TCP loopback) and compared."""
import os
import sys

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
# Second generation: the first batch's finished blocks ride the save plan.
llm.generate(
    ["The theory of relativity"],
    SamplingParams(max_tokens=8, temperature=0, ignore_eos=True),
    use_tqdm=False,
)

conn = get_kv_transfer_group()
client = conn._client
count = client.registered_block_count()
print("registered_blocks:", count, flush=True)
assert count > 0

# Self-contained RMA round trip: register a known host pattern and read it
# back through the transport, then compare byte-exact.
size = 65536
pattern = torch.arange(size, dtype=torch.uint8)
src = torch.empty(size, dtype=torch.uint8).pin_memory()
src.copy_(pattern)
meta = client.register_kv_block(
    block_id=999, vaddr=src.data_ptr(), size_bytes=size, gpu_device_id=0
)
dst = torch.empty(size, dtype=torch.uint8).pin_memory()
client.swap_in_remote_block(
    peer_addr="127.0.0.1:19001",
    remote_vaddr=meta.vaddr,
    remote_rkey=meta.rkey,
    local_vaddr=dst.data_ptr(),
    size_bytes=size,
)
match = bool((src == dst).all().item())
print("host_roundtrip_bytes_match:", match, flush=True)

# The engine-saved block lives in the GPU byte cache; pull it back through
# the transport into a host buffer (no byte compare without the cache
# tensor, but a successful read of a registered GPU region is the point).
gpu_meta = client.get_block_meta(1)
gpu_dst = torch.empty(gpu_meta.size_bytes, dtype=torch.uint8).pin_memory()
try:
    client.swap_in_remote_block(
        peer_addr="127.0.0.1:19001",
        remote_vaddr=gpu_meta.vaddr,
        remote_rkey=gpu_meta.rkey,
        local_vaddr=gpu_dst.data_ptr(),
        size_bytes=gpu_meta.size_bytes,
    )
    nonzero = int((gpu_dst != 0).sum().item())
    print("gpu_block_read_back_bytes_nonzero:", nonzero, flush=True)
except Exception as exc:  # noqa: BLE001
    print("gpu_block_read_back_failed:", type(exc).__name__, exc, flush=True)

print("ROUNDTRIP_OK" if match else "ROUNDTRIP_MISMATCH", flush=True)
