"""GPU round-trip — server side: register a CUDA tensor pattern with the
RMA engine and serve it to a second process."""
import json
import os
import sys
import time

sys.path.insert(0, "/root/workspace/vllm-pspkv")

import torch  # noqa: E402

from virthub.vllm import _default_config_dict, _get_native_client  # noqa: E402

torch.cuda.init()
client = _get_native_client(_default_config_dict())

size = 65536
pattern = (torch.arange(size, dtype=torch.uint8) % 251)
gpu_buf = torch.empty(size, dtype=torch.uint8, device="cuda")
gpu_buf.copy_(pattern)

meta = client.register_kv_block(
    block_id=777, vaddr=gpu_buf.data_ptr(), size_bytes=size, gpu_device_id=0
)
out = {
    "peer_addr": "127.0.0.1:19002",
    "block": {"vaddr": meta.vaddr, "rkey": meta.rkey, "size": size},
}
with open("/tmp/virthub_gpu_meta.json", "w") as f:
    json.dump(out, f)
print("GPU_META_DUMPED", flush=True)
time.sleep(120)
print("GPU_SERVER_DONE", flush=True)
