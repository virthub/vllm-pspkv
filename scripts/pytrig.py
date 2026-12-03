"""Find what triggers the fixed-mode row-0 misread: q variant x V probe."""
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


def build(packed, mags_distinct):
    cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(CTX, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            if mags_distinct:
                mag = (tin % 16) + 1
            else:
                mag = 2
            nib = mag & 0x7
            for kv in range(NUM_KV):
                if packed:
                    k_off = b * page + tin * 128 * 8 + kv * 128
                else:
                    k_off = b * page + (tin * NUM_KV + kv) * HEAD_DIM
                if kv == 5:
                    if packed:
                        for i in range(8):
                            cache[k_off + 96 + i] = nib | (nib << 4)
                    else:
                        for i in range(16):
                            cache[k_off + 96 + i] = nib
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
roffs_pk = torch.tensor([[0, 128, 256, 384, 512, 640, 768, 896, 1024]] * 2,
                        dtype=torch.int32, device="cuda")


def run(roffs_arg, cache, v_cache, q):
    out = torch.zeros_like(q)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        q, cache, v_cache, block_tables, ctxs, prec, kft,
        roffs_arg, offsets, scales, SOFTMAX_SCALE, NUM_KV,
        HEAD_DIM, -1, out,
    )
    return out


def w_at(cache, packed, q, t0):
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
        cache, v_cache, q,
    )
    return out[0, 10, 0].item()


q1 = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")
q1[0, 10, 96] = 1.0
q2 = torch.full((1, 16, 128), 0.001, dtype=torch.float16, device="cuda")
for name, q in (("onehot96", q1), ("uniform", q2)):
    for mags in (True, False):
        cu = build(False, mags)
        cp = build(True, mags)
        un0 = w_at(cu, False, q, 0)
        pk0 = w_at(cp, True, q, 0)
        un1 = w_at(cu, False, q, 1)
        pk1 = w_at(cp, True, q, 1)
        un128 = w_at(cu, False, q, 128)
        pk128 = w_at(cp, True, q, 128)
        print(
            f"{name} mags_distinct={mags}: "
            f"w(0) un={un0:.6f} pk={pk0:.6f} eq0={un0==pk0} | "
            f"w(1) un={un1:.6f} pk={pk1:.6f} eq1={un1==pk1} | "
            f"w(128) un={un128:.6f} pk={pk128:.6f} eq128={un128==pk128}"
        )
