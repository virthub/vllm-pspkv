import os
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
local = int(os.environ.get("LOCAL_RANK", rank))
torch.npu.set_device(local)
dist.init_process_group("hccl", rank=rank, world_size=world)
x = torch.ones(1024, dtype=torch.float32, device=f"npu:{local}")
dist.all_reduce(x)
torch.npu.synchronize()
if rank == 0:
    print("HCCL_OK", x[0].item(), "world", world, flush=True)
dist.destroy_process_group()
