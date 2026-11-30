"""GPU round-trip — client side: pull the registered CUDA region and
compare byte-exact against the known pattern."""
import json
import os
import sys
import time

sys.path.insert(0, "/root/workspace/vllm-pspkv")

import torch  # noqa: E402

meta_path = "/tmp/virthub_gpu_meta.json"
for _ in range(60):
    if os.path.exists(meta_path):
        break
    time.sleep(2)
else:
    print("CLIENT_FAILED: no meta file", flush=True)
    sys.exit(1)

with open(meta_path) as f:
    meta = json.load(f)

from virthub.vllm import _default_config_dict, _get_native_client  # noqa: E402

client = _get_native_client(_default_config_dict())
b = meta["block"]
dst = torch.empty(b["size"], dtype=torch.uint8).pin_memory()
client.swap_in_remote_block(
    peer_addr=meta["peer_addr"],
    remote_vaddr=b["vaddr"],
    remote_rkey=b["rkey"],
    local_vaddr=dst.data_ptr(),
    size_bytes=b["size"],
)
pattern = torch.arange(b["size"], dtype=torch.uint8) % 251
match = bool((dst == pattern).all().item())
print("gpu_roundtrip_exact:", match, flush=True)
print("GPU_CLIENT_OK" if match else "GPU_CLIENT_MISMATCH", flush=True)
