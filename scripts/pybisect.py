"""Bisect the packed-path misread: one-hot queries isolate single K dims.

score(t) = q . K(t, kv, :) -> with a one-hot query at dim d0, the softmax
depends only on K(:, kv, d0). A V probe V(t, d) = t turns the output into the
weighted mean token position, one scalar per (head, d) — identical across dims.
Where packed differs from unpacked, K(:, kv, d0) is misread.
"""
import ast
import os
import re
import sys

os.environ.setdefault("PSPKV_TC_NUM_SPLITS", "16")
sys.path.insert(0, "/root/workspace/vllm-pspkv")
import torch
import vllm._C  # noqa: F401

LOG = "/root/workspace/rf6.log"
DUMP = "/tmp/ref_l0_packed.pt"
NUM_KV = 8
HEAD_DIM = 128
NUM_GROUPS = 8
BLOCK = 128
SOFTMAX_SCALE = 0.08838834764831845

d = torch.load(DUMP)
Kp, Vp = d["K"], d["V"]
kft, sc, bt, ctx, NB = d["kft"], d["sc"], d["bt"], d["ctx"], d["num_blocks"]

lines = [line.rstrip("\n") for line in open(LOG)]
start = next(
    i for i, l in enumerate(lines)
    if re.search(r"layer=0 bt=.* ctx=(\d+)", l)
    and int(re.search(r"ctx=(\d+)", l).group(1)) > 128
)


def parse_after(key):
    for line in lines[start + 1 :]:
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            return torch.tensor(
                [float(x) for x in ast.literal_eval(m.group(1))],
                dtype=torch.float32,
            )


qall = parse_after("qall").reshape(16, 128)
k0 = parse_after("k0")
v0 = parse_after("v0")

pb2 = bt[(ctx - 1) // 128]
k0q = torch.empty(128)
for g in range(NUM_GROUPS):
    fmt = int(kft[pb2, 0, g].item())
    s = float(sc[pb2, 0, g].item())
    x = k0[g * 16 : g * 16 + 16]
    if fmt == 3:
        q = torch.round(x / s).clamp(-7.0, 7.0)
        k0q[g * 16 : g * 16 + 16] = q * s
    else:
        k0q[g * 16 : g * 16 + 16] = (
            (x / s).to(torch.float8_e4m3fn).to(torch.float32) * s
        )
v0q = torch.empty(128)
for g in range(NUM_GROUPS):
    s = float(sc[NB + pb2, 0, g].item())
    x = v0[g * 16 : g * 16 + 16]
    q = torch.round(x / s).clamp(-7.0, 7.0)
    v0q[g * 16 : g * 16 + 16] = q * s

Kf = torch.zeros(206, 8, 128)
Kf[:205] = Kp
Kf[205, 0] = k0q
kft_mine = torch.stack([kft[bt[0]], kft[bt[1]]])
sc_mine = torch.stack(
    [sc[bt[0]], sc[bt[1]], sc[NB + bt[0]], sc[NB + bt[1]]]
).reshape(2, 2, 8, 8)

k_block_bytes = BLOCK * NUM_KV * HEAD_DIM
v_block_bytes = BLOCK * NUM_KV * (HEAD_DIM // 2)
page = k_block_bytes + v_block_bytes


def e4m3_bytes(x):
    return x.to(torch.float8_e4m3fn).view(torch.uint8)


def fp4_nib(x, s):
    q = torch.round(x / s).clamp(-7, 7).to(torch.int32)
    return (q.abs().to(torch.uint8) & 0x7) | torch.where(
        q < 0, torch.tensor(8, dtype=torch.uint8), torch.tensor(0, dtype=torch.uint8)
    )


def make_roffs(kft2):
    offs = [0]
    for kv in range(NUM_KV):
        w = sum(8 if kft2[kv, g].item() == 3 else 16 for g in range(NUM_GROUPS))
        offs.append(offs[-1] + (w + 15) // 16 * 16)
    return offs


def build_kcache(packed):
    cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(206, t0 + BLOCK)
        for t in range(t0, t1):
            tin = t - t0
            for kv in range(NUM_KV):
                row = kft_mine[b, kv].tolist()
                if packed:
                    ro = make_roffs(kft_mine[b])
                    k_off = b * page + tin * ro[8] + ro[kv]
                else:
                    k_off = b * page + (tin * NUM_KV + kv) * HEAD_DIM
                goff = 0
                for g in range(NUM_GROUPS):
                    s = float(sc_mine[0, b, kv, g].item())
                    xs = Kf[t, kv, g * 16 : g * 16 + 16]
                    if row[g] == 3:
                        nibs = fp4_nib(xs, s)
                        if packed:
                            for i in range(8):
                                cache[k_off + goff + i] = (
                                    nibs[2 * i] | (nibs[2 * i + 1] << 4)
                                )
                            goff += 8
                        else:
                            cache[k_off + g * 16 : k_off + g * 16 + 16] = nibs
                            goff += 16
                    else:
                        cache[k_off + goff : k_off + goff + 16] = e4m3_bytes(xs / s)
                        goff += 16
    return cache


cache_un = build_kcache(packed=False)
cache_pk = build_kcache(packed=True)
roffs_pk = torch.tensor(
    [make_roffs(kft_mine[0]), make_roffs(kft_mine[1])],
    dtype=torch.int32, device="cuda",
)
prec = torch.full((2,), 1 | (3 << 2), dtype=torch.uint8, device="cuda")
offsets = torch.tensor(
    [0, page, k_block_bytes, page + k_block_bytes],
    dtype=torch.int32, device="cuda",
)
block_tables = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
ctxs = torch.tensor([ctx], dtype=torch.int32, device="cuda")

# V probe: V(t, d) = t for every dim -> out(h, d) = weighted mean token pos.
# fp4 magnitude is capped at 7, so use V scale 30 (t/30 <= 6.9 fits in 0..7).
sc_probe = sc_mine.clone()
sc_probe[1] = 30.0
Vprobe = torch.zeros(206, 8, 128, device="cuda")
for t in range(206):
    Vprobe[t] = t
v_cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
for b in range(2):
    t0 = b * BLOCK
    t1 = min(206, t0 + BLOCK)
    for t in range(t0, t1):
        tin = t - t0
        for kv in range(NUM_KV):
            v_off = b * page + k_block_bytes + (tin * NUM_KV + kv) * 64
            for g in range(NUM_GROUPS):
                s = 30.0
                xs = Vprobe[t, kv, g * 16 : g * 16 + 16]
                nibs = fp4_nib(xs, s)
                for i in range(8):
                    v_cache[v_off + g * 8 + i] = nibs[2 * i] | (nibs[2 * i + 1] << 4)


def run(roffs_arg, cache, q):
    out = torch.zeros_like(q)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        q, cache, v_cache, block_tables, ctxs, prec, kft_mine,
        roffs_arg, offsets, sc_probe, SOFTMAX_SCALE, NUM_KV,
        HEAD_DIM, -1, out,
    )
    return out


def meanpos(out, h):
    return out[0, h, 0].item()


print("d0      meanpos_un  meanpos_pk   diff")
for d0 in range(0, 128, 4):
    q = torch.zeros(1, 16, 128, dtype=torch.float16, device="cuda")
    q[0, 10, d0] = 1.0
    un = run(torch.empty(0, dtype=torch.int32, device="cuda"), cache_un, q)
    pk = run(roffs_pk, cache_pk, q)
    mu, mp = meanpos(un, 10), meanpos(pk, 10)
    flag = "  <--" if abs(mu - mp) > 1e-3 else ""
    print(f"{d0:3d}  {mu:10.4f}  {mp:10.4f}  {abs(mu-mp):9.2e}{flag}")
