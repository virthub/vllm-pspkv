import torch
import torch_npu

torch.ops.load_library("/assets/libpspkv-write-nz-bulk.so")
dev = "npu:0"
torch.npu.set_device(0)
torch.manual_seed(0)
tokens, heads, dim, pages, page = 5, 2, 128, 8, 128
slots = torch.tensor([0, 3, 7, 12, -1], dtype=torch.int32, device=dev)
k = torch.randn(tokens, heads, dim, device=dev, dtype=torch.float16) * 0.5
v = torch.randn(tokens, heads, dim, device=dev, dtype=torch.float16) * 0.5
ik = torch.full((heads, dim), 0.0625, device=dev, dtype=torch.float16)
ok = torch.zeros((heads, dim), device=dev, dtype=torch.float16)
iv = torch.full((heads, dim), 0.0625, device=dev, dtype=torch.float16)
ov = torch.zeros((heads, dim), device=dev, dtype=torch.float16)
shape = (pages, heads, dim // 32, page, 32)
ck = torch.zeros(shape, device=dev, dtype=torch.int8)
cv = torch.zeros(shape, device=dev, dtype=torch.int8)
status = torch.empty(tokens * 8, device=dev, dtype=torch.int32)
torch.ops.pspkv_ascend_write_nz.scatter_nz_bulk(k, v, ck, cv, ik, ok, iv, ov, slots, status)
torch.npu.synchronize()


def ref(x, inv, off):
    return torch.clamp(torch.round((x * inv + off).float()), -128, 127).to(torch.int8)


def unpack(c):
    return c.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)


# writer result: convert NZ -> ND [slot,head,dim]
got_k = ck.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)
got_v = cv.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)
exp_k = unpack(torch.zeros(shape, device=dev, dtype=torch.int8))
exp_v = unpack(torch.zeros(shape, device=dev, dtype=torch.int8))
exp_k = torch.zeros(pages * page, heads, dim, device=dev, dtype=torch.int8)
exp_v = torch.zeros_like(exp_k)
for t in range(tokens):
    s = int(slots[t])
    if s < 0:
        continue
    exp_k[s] = ref(k[t], ik, ok)
    exp_v[s] = ref(v[t], iv, ov)
print(
    "WRITER_NZ",
    "k_mismatch",
    int((got_k != exp_k).sum()),
    "v_mismatch",
    int((got_v != exp_v).sum()),
    "maxk",
    int((got_k - exp_k).abs().max()),
    "maxv",
    int((got_v - exp_v).abs().max()),
)
print("STATUS", status.cpu().tolist())
# compare with native scatter op on same data
ck2 = torch.zeros(shape, device=dev, dtype=torch.int8)
cv2 = torch.zeros_like(ck2)
nz_k = ck2.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)  # not used; keep separate
# native op wants 5D view, int8 key/value
ki = ref(k, ik, ok)
vi = ref(v, iv, ov)
# build five_d as actual NZ storage
k5 = torch.zeros(shape, device=dev, dtype=torch.int8)
v5 = torch.zeros_like(k5)
torch_npu.npu_scatter_pa_kv_cache(key=ki, value=vi, key_cache=k5, value_cache=v5, slot_mapping=slots)
torch.npu.synchronize()
n_k = k5.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)
n_v = v5.permute(0, 3, 1, 2, 4).reshape(pages * page, heads, dim)
print(
    "NATIVE_NZ",
    "k_mismatch_vs_writer",
    int((n_k != got_k).sum()),
    "v_mismatch_vs_writer",
    int((n_v != got_v).sum()),
    "k_vs_ref",
    int((n_k != exp_k).sum()),
    "v_vs_ref",
    int((n_v != exp_v).sum()),
)
