import time

import torch
import torch_npu

torch.ops.load_library("/assets/libpspkv-write-nz-bulk.so")
torch.npu.set_device(0)
dev = "npu:0"
torch.manual_seed(0)
for tokens in (32768, 131072, 262144):
    heads, dim, page = 8, 128, 128
    pages = max(1, (tokens + page - 1) // page)
    k = torch.randn(tokens, heads, dim, device=dev, dtype=torch.float16) * 0.5
    v = torch.randn_like(k)
    ik = torch.full((heads, dim), 0.0625, device=dev, dtype=torch.float16)
    ok = torch.zeros((heads, dim), device=dev, dtype=torch.float16)
    iv = ik.clone()
    ov = ok.clone()
    slots = torch.arange(tokens, dtype=torch.int32, device=dev)
    shape = (pages, heads, dim // 32, page, 32)
    ck = torch.zeros(shape, device=dev, dtype=torch.int8)
    cv = torch.zeros_like(ck)
    status = torch.empty(tokens * 8, device=dev, dtype=torch.int32)
    # warm
    for _ in range(2):
        torch.ops.pspkv_ascend_write_nz.scatter_nz_bulk(k, v, ck, cv, ik, ok, iv, ov, slots, status)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        torch.ops.pspkv_ascend_write_nz.scatter_nz_bulk(k, v, ck, cv, ik, ok, iv, ov, slots, status)
    torch.npu.synchronize()
    fused = (time.perf_counter() - t0) / 3

    # baseline: torch quantize + native scatter
    def q(x):
        return torch.clamp(torch.round(x.float() / 0.0625), -128, 127).to(torch.int8)

    ki = q(k)
    vi = q(v)
    k5 = torch.zeros(shape, device=dev, dtype=torch.int8)
    v5 = torch.zeros_like(k5)
    for _ in range(2):
        torch_npu.npu_scatter_pa_kv_cache(key=ki, value=vi, key_cache=k5, value_cache=v5, slot_mapping=slots)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        ki = q(k)
        vi = q(v)
        torch_npu.npu_scatter_pa_kv_cache(key=ki, value=vi, key_cache=k5, value_cache=v5, slot_mapping=slots)
    torch.npu.synchronize()
    base = (time.perf_counter() - t0) / 3
    print(
        f"WRITER tokens={tokens} fused={fused * 1000:.2f}ms base_quant_scatter={base * 1000:.2f}ms ratio={fused / base:.3f}"
    )
