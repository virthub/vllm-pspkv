"""Two-process RMA test — client side.

Reads the server's metas and pulls the registered regions over the
software-TCP transport into local pinned buffers, then verifies them:
block 999 byte-exact against the known pattern, block 1 against the
server's checksum.
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

import torch  # noqa: E402

meta_path = "/tmp/virthub_meta.json"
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

# Block 999: byte-exact against the known pattern.
b = meta["block999"]
dst = torch.empty(b["size"], dtype=torch.uint8).pin_memory()
client.swap_in_remote_block(
    peer_addr=meta["peer_addr"],
    remote_vaddr=b["vaddr"],
    remote_rkey=b["rkey"],
    local_vaddr=dst.data_ptr(),
    size_bytes=b["size"],
)
pattern = (torch.arange(b["size"], dtype=torch.uint8) % 251)
match999 = bool((dst == pattern).all().item())
print("block999_exact:", match999, flush=True)

# Block 1: checksum match against the engine-saved block.
b1 = meta["block1"]
dst1 = torch.empty(b1["size"], dtype=torch.uint8).pin_memory()
client.swap_in_remote_block(
    peer_addr=meta["peer_addr"],
    remote_vaddr=b1["vaddr"],
    remote_rkey=b1["rkey"],
    local_vaddr=dst1.data_ptr(),
    size_bytes=b1["size"],
)
got_sum = int(dst1.to(torch.int64).sum().item())
match1 = got_sum == b1["checksum"]
print(
    "block1_checksum_match:", match1,
    "got:", got_sum, "expected:", b1["checksum"],
    flush=True,
)
print("CLIENT_OK" if (match999 and match1) else "CLIENT_MISMATCH", flush=True)
