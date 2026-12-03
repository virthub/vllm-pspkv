"""Synthetic probe: kv5's fp4 group holds per-row mag = (tin % 16) + 1.

All K scales = 1, q one-hot at dim 96, V one-hot per token -> w(t) readout.
score(t) = mag_eff(t) * softmax_scale -> mag_eff = ln(w)/scale + C. Compare the
packed path's effective mags against the unpacked (ground truth = tin%16+1).
"""
import os
import sys

os.environ.setdefault("PSPKV_TC_NUM_SPLITS", "16")
sys.path.insert(0, "/root/workspace/vllm-pspkv")
import torch
import vllm._C  # noqa: F401

NUM_KV = 8
HEAD_DIM = 128
NUM_GROUPS = 8
BLOCK = 128
CTX = 206
SOFTMAX_SCALE = 0.08838834764831845

k_block_bytes = BLOCK * NUM_KV * HEAD_DIM
v_block_bytes = BLOCK * NUM_KV * (HEAD_DIM // 2)
page = k_block_bytes + v_block_bytes


def build(packed):
    cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
    ro = [0] + [128] * 8  # uniform 128-byte rows for this probe
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(CTX, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            mag = tin % 16 + 1
            nib = (mag & 0x7)
            for kv in range(NUM_KV):
                if packed:
                    k_off = b * page + tin * 128 * 8 + kv * 128
                else:
                    k_off = b * page + (tin * NUM_KV + kv) * HEAD_DIM
                if kv == 5:
                    # fp4 group at dims 96..111 (bytes 96..103): mag everywhere
                    if packed:
                        for i in range(8):
                            cache[k_off + 96 + i] = nib | (nib << 4)
                    else:
                        for i in range(16):
                            cache[k_off + 96 + i] = nib
                else:
                    # all-fp8 K = 0
                    pass
    return cache


kft = torch.full((2, 8, 8), 1, dtype=torch.uint8, device="cuda")
kft[:, 5, 6] = 3
scales = torch.ones(2, 2, 8, 8, device="cuda")
prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device="cuda")
offsets = torch.tensor(
    [0, page, k_block_bytes, page + k_block_bytes],
    dtype=torch.int32, device="cuda",
)
block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
ctxs = torch.tensor([CTX], dtype=torch.int32, device="cuda")
q = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")
q[0, 10, 96] = 1.0
roffs_pk = torch.tensor([[0, 128, 256, 384, 512, 640, 768, 896, 1024]] * 2,
                        dtype=torch.int32, device="cuda")


def run(roffs_arg, cache, v_cache):
    out = torch.zeros_like(q)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        q, cache, v_cache, block_tables, ctxs, prec, kft,
        roffs_arg, offsets, scales, SOFTMAX_SCALE, NUM_KV,
        HEAD_DIM, -1, out,
    )
    return out


def weights(cache, packed):
    w = torch.zeros(CTX)
    for t0 in range(CTX):
        v_cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
        b = t0 // 128
        tin = t0 % 128
        for kv in range(NUM_KV):
            v_off = b * page + k_block_bytes + (tin * NUM_KV + kv) * 64
            for g in range(8):
                for i in range(8):
                    v_cache[v_off + g * 8 + i] = 0x11
        out = run(
            roffs_pk if packed else torch.empty(0, dtype=torch.int32, device="cuda"),
            cache, v_cache,
        )
        w[t0] = out[0, 10, 0].item()
    return w


cache_un = build(False)
cache_pk = build(True)
w_un = weights(cache_un, False)
w_pk = weights(cache_pk, True)
torch.cuda.synchronize()
import math

print("t   tin%16  mag_true  mag_un  mag_pk")
for t in [0, 1, 15, 16, 31, 32, 47, 63, 64, 79, 95, 96, 111, 127, 128, 143, 144, 159, 191, 192, 205]:
    mag_true = t % 16 + 1
    mu = math.log(max(w_un[t], 1e-30)) / SOFTMAX_SCALE
    mp = math.log(max(w_pk[t], 1e-30)) / SOFTMAX_SCALE
    # normalize by the mag-16 token of the same tile (ln-w is up to a constant)
    base = (t // 16) * 16 + 15
    if base >= CTX:
        base = CTX - 1
    c = math.log(max(w_un[base], 1e-30)) / SOFTMAX_SCALE
    mag_un = mu - c + 16
    cp = math.log(max(w_pk[base], 1e-30)) / SOFTMAX_SCALE
    mag_pk = mp - cp + 16
    print(f"{t:3d}  {t%16:4d}  {mag_true:7d}  {mag_un:8.3f}  {mag_pk:8.3f}")
