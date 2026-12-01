"""Triton fused INT8-KV decode attention for Ascend 910B3 (prototype).

Layouts (vLLM-Ascend C8):
  q       [B, Hq, D] fp16
  k_cache [num_blocks, block_size, Hkv, D] int8
  v_cache [num_blocks, block_size, Hkv, D] int8
  k_scale/k_offset/v_scale/v_offset [Hkv, D] fp16
  block_table [B, max_blocks] int32
  seq_lens [B] int32
  out     [B, Hq, D] fp16

One program per (batch, q_head).  QK^T and PV use tl.dot (Cube); the int8
dequant is fused into the load path.  This is the kernel-level proof of the
"no FP16 KV materialization" design before porting to Ascend C.
"""
import os
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _decode_int8_kv(
    q_ptr, k_ptr, v_ptr,
    ks_ptr, ko_ptr, vs_ptr, vo_ptr,
    bt_ptr, sl_ptr, out_ptr,
    B: tl.constexpr, Hq: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr,
    block_size: tl.constexpr, max_blocks: tl.constexpr,
    scale: tl.constexpr, BLOCK_M: tl.constexpr, TILE_N: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // Hq
    hq = pid % Hq
    kvh = hq // (Hq // Hkv)

    d = tl.arange(0, D)
    q = tl.load(q_ptr + (b * Hq + hq) * D + d).to(tl.float16)
    ksc = tl.load(ks_ptr + kvh * D + d).to(tl.float32)
    koff = tl.load(ko_ptr + kvh * D + d).to(tl.float32)
    vsc = tl.load(vs_ptr + kvh * D + d).to(tl.float32)
    voff = tl.load(vo_ptr + kvh * D + d).to(tl.float32)

    # row 0 is the real query; rows 1..BLOCK_M-1 are padding for Cube dot.
    q2 = tl.broadcast_to(q[None, :], (BLOCK_M, D))
    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)

    n0 = tl.arange(0, TILE_N)
    seqlen = tl.load(sl_ptr + b)
    for bi in range(0, max_blocks):
        blk = tl.load(bt_ptr + b * max_blocks + bi)
        for sub in tl.static_range(0, block_size // TILE_N):
            n = sub * TILE_N + n0
            tok = bi * block_size + n
            mask = tok < seqlen
            if NZ:
                # NZ layout: [blocks, Hkv, D/32, block_size, 32]
                nzoff = (((blk * Hkv + kvh) * (D // 32) + d[None, :] // 32) * block_size + n[:, None]) * 32 + (d[None, :] % 32)
            else:
                nzoff = (((blk * block_size + n)[:, None]) * Hkv + kvh) * D + d[None, :]
            kp = k_ptr + nzoff
            k8 = tl.load(kp)
            k = (k8.to(tl.float32) - koff[None, :]) * ksc[None, :]
            k = tl.where(mask[:, None], k, 0.0).to(tl.float16)
            qk = tl.dot(q2, tl.trans(k), out_dtype=tl.float32) * scale  # [M,N]
            qk = tl.where(mask[None, :], qk, -float("inf"))
            m_new = tl.maximum(m, tl.max(qk, axis=1))
            p = tl.exp(qk - m_new[:, None])
            alpha = tl.exp(m - m_new)
            l = l * alpha + tl.sum(p, axis=1)
            vp = v_ptr + nzoff
            v8 = tl.load(vp)
            v = (v8.to(tl.float32) - voff[None, :]) * vsc[None, :]
            v = tl.where(mask[:, None], v, 0.0).to(tl.float16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
            m = m_new

    rows = tl.arange(0, BLOCK_M)
    out = tl.sum(tl.where(rows[:, None] == 0, acc, 0.0), axis=0)
    l0 = tl.sum(tl.where(rows == 0, l, 0.0))
    tl.store(out_ptr + (b * Hq + hq) * D + d, (out / l0).to(tl.float16))


def triton_decode_int8(q, k_cache, v_cache, k_scale, k_offset, v_scale, v_offset,
                       block_table, seq_lens, scale=0.08838834764831845,
                       block_size=128):
    B, Hq, D = q.shape
    Hkv = k_scale.shape[0]
    max_blocks = block_table.shape[1]
    out = torch.empty_like(q)
    _decode_int8_kv[(B * Hq,)](
        q, k_cache, v_cache, k_scale, k_offset, v_scale, v_offset,
        block_table, seq_lens, out,
        B, Hq, Hkv, D, block_size, max_blocks, scale, 16, 64,
        int(os.environ.get("PSPKV_INT8_ND", "0")) == 0,
    )
    return out


def ref_decode_int8(q, k_cache, v_cache, k_scale, k_offset, v_scale, v_offset,
                    block_table, seq_lens, scale, block_size=128):
    B, Hq, D = q.shape
    Hkv = k_scale.shape[0]
    S = int(seq_lens[0].item())
    nb = (S + block_size - 1) // block_size
    k = torch.empty((S, Hkv, D), dtype=torch.float32, device=q.device)
    v = torch.empty_like(k)
    for bi in range(nb):
        blk = int(block_table[0, bi].item())
        for h in range(Hkv):
            k[bi * block_size:(bi + 1) * block_size, h] = (
                (k_cache[blk, :, h].float() - k_offset[h]) * k_scale[h])
            v[bi * block_size:(bi + 1) * block_size, h] = (
                (v_cache[blk, :, h].float() - v_offset[h]) * v_scale[h])
    out = torch.empty_like(q)
    for h in range(Hq):
        kh = h // (Hq // Hkv)
        s = (q[0, h].float()[None, :] * k[:S, kh]).sum(-1) * scale
        p = torch.softmax(s, -1)
        out[0, h] = (p[:, None] * v[:S, kh]).sum(0).to(q.dtype)
    return out


def bench(fn, warmup=10, rep=50):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    import time
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / rep * 1e6


if __name__ == "__main__":
    torch.manual_seed(0)
    B, Hq, Hkv, D, S = 1, 16, 2, 128, 512
    block_size = 128
    nb = (S + block_size - 1) // block_size
    max_blocks = 4
    dev = "npu"
    q = torch.randn(B, Hq, D, device=dev, dtype=torch.float16) * 0.1
    k_cache = torch.randint(-128, 127, (max_blocks, Hkv, D // 32, block_size, 32), device=dev, dtype=torch.int8)
    v_cache = torch.randint(-128, 127, (max_blocks, Hkv, D // 32, block_size, 32), device=dev, dtype=torch.int8)
    # ND views for the reference / vendor FIA
    k_nd = k_cache.permute(0, 3, 1, 2, 4).reshape(max_blocks, block_size, Hkv, D)
    v_nd = v_cache.permute(0, 3, 1, 2, 4).reshape(max_blocks, block_size, Hkv, D)
    k_scale = torch.full((Hkv, D), 0.0625, device=dev, dtype=torch.float16)
    k_offset = torch.zeros((Hkv, D), device=dev, dtype=torch.float16)
    v_scale = k_scale.clone()
    v_offset = k_offset.clone()
    block_table = torch.arange(max_blocks, device=dev, dtype=torch.int32)[None, :]
    seq_lens = torch.tensor([S], device=dev, dtype=torch.int32)
    scale = D ** -0.5

    got = triton_decode_int8(q, k_cache, v_cache, k_scale, k_offset, v_scale, v_offset,
                             block_table, seq_lens, scale, block_size)
    ref = ref_decode_int8(q, k_nd, v_nd, k_scale, k_offset, v_scale, v_offset,
                          block_table, seq_lens, scale, block_size)
    print("max_abs", (got.float() - ref.float()).abs().max().item())

    q2 = q.clone()
    t = bench(lambda: triton_decode_int8(q2, k_cache, v_cache, k_scale, k_offset,
                                         v_scale, v_offset, block_table, seq_lens, scale, block_size))
    print(f"triton_decode_int8_us {t:.2f}")

    # vendor int8 FIA reference (same layout, BNSD)
    def fia():
        return torch_npu.npu_fused_infer_attention_score(
            q2.unsqueeze(2), k_cache, v_cache,
            key_antiquant_scale=k_scale.unsqueeze(0).unsqueeze(2),
            key_antiquant_offset=k_offset.unsqueeze(0).unsqueeze(2),
            value_antiquant_scale=v_scale.unsqueeze(0).unsqueeze(2),
            value_antiquant_offset=v_offset.unsqueeze(0).unsqueeze(2),
            block_table=block_table, actual_seq_lengths_kv=seq_lens,
            num_heads=Hq, num_key_value_heads=Hkv, input_layout="BNSD",
            scale=scale, block_size=block_size, key_antiquant_mode=0,
            value_antiquant_mode=0, sparse_mode=0)
    try:
        o = fia()
        print("fia ok", o[0].shape)
        print(f"fia_us {bench(fia):.2f}")
    except Exception as e:
        print("fia failed", type(e).__name__, str(e)[:200])

    k16 = k_nd.float().to(torch.float16)
    v16 = v_nd.float().to(torch.float16)

    def fia16():
        return torch_npu.npu_fused_infer_attention_score(
            q2.unsqueeze(2), k16, v16,
            block_table=block_table, actual_seq_lengths_kv=seq_lens,
            num_heads=Hq, num_key_value_heads=Hkv, input_layout="BNSD",
            scale=scale, block_size=block_size, sparse_mode=0)
    try:
        o = fia16()
        print("fia16 ok", o[0].shape)
        print(f"fia16_us {bench(fia16):.2f}")
    except Exception as e:
        print("fia16 failed", type(e).__name__, str(e)[:200])
