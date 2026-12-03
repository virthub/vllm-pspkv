"""Offline repro: rebuild packed/unpacked layer-0 caches from the engine's own
dequantized values + scales + fmts, then run the mixed TC kernel on both and
compare. Uses the engine's real query/context so the engine-scale divergence
(heads 10-11, kv head 5, fp4 at group 6) reproduces without an engine run.
"""
import ast
import os
import re
import sys

os.environ.setdefault("PSPKV_TC_NUM_SPLITS", "16")
import sys
sys.path.insert(0, "/root/workspace/vllm-pspkv")
import torch
import vllm._C  # noqa: F401  (registers torch.ops.psp_kv)

LOG = os.environ.get("LOG", "/root/workspace/verify2-packed.log")
DUMP = "/tmp/ref_l0_packed.pt"
NUM_KV = 8
HEAD_DIM = 128
NUM_GROUPS = 8
BLOCK = 128
SOFTMAX_SCALE = 0.08838834764831845

import sys

LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 0
d = torch.load(DUMP)
Kp = d["K_all"][LAYER]  # [205, 8, 128] prompt rows, kv 0..7
Vp = d["V_all"][LAYER]
kft = d["kft_all"][LAYER]  # [3288, 8, 8]
sc = d["sc_all"][LAYER]    # [6576, 8, 8]
bt = d["bt"]
ctx = d["ctx"]
NB = d["num_blocks"]

# Parse the real decode step's qall/k0/v0 from the engine log.
lines = [line.rstrip("\n") for line in open(LOG)]
start = None
for i, line in enumerate(lines):
    m = re.search(r"layer=0 bt=.* ctx=(\d+)", line)
    if m and int(m.group(1)) > 128:
        start = i
        break
assert start is not None


def parse_after(key):
    for line in lines[start + 1 :]:
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            return torch.tensor(
                [float(x) for x in ast.literal_eval(m.group(1))],
                dtype=torch.float32,
            )
    raise SystemExit(f"{key} missing")


qall = parse_after("qall").reshape(16, 128)
k0 = parse_after("k0")
v0 = parse_after("v0")

# Quantize the current token exactly like the writer (pb = bt[1]). For
# LAYER != 0 there is no per-layer k0/v0 dump; use a synthetic unit row so the
# repro still exercises every kv head's mixed-row decode.
if LAYER != 0:
    k0 = torch.randn(128)
    v0 = torch.randn(128)
# Quantize the current token exactly like the writer (pb = bt[1]).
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

# Full K/V for the context: block 0 = 128 prompt rows, block 1 = the rest of
# the prompt + the current token. The reference dump may hold extra unwritten
# decode slots (the engine only writes as many rows as it decodes), so keep
# exactly the prompt rows plus the current token.
num_prompt = ctx - 1
num_rows = num_prompt + 1
Kf = torch.zeros(num_rows, 8, 128)
Vf = torch.zeros(num_rows, 8, 128)
Kf[:num_prompt] = Kp[:num_prompt]
Vf[:num_prompt] = Vp[:num_prompt]
Kf[num_prompt, 0] = k0q
Vf[num_prompt, 0] = v0q

# Remap the engine's physical blocks 1,2 -> repro blocks 0,1.
PB = {bt[0]: 0, bt[1]: 1}
kft_mine = torch.stack([kft[bt[0]], kft[bt[1]]])          # [2, 8, 8]
sc_mine = torch.stack(
    [sc[bt[0]], sc[bt[1]], sc[NB + bt[0]], sc[NB + bt[1]]]
).reshape(2, 2, 8, 8)  # [K|V, blocks, kv, groups]


def e4m3_bytes(x):
    y = x.to(torch.float8_e4m3fn)
    return y.view(torch.uint8)


def fp4_nib(x, s):
    q = torch.round(x / s).clamp(-7, 7).to(torch.int32)
    return (q.abs().to(torch.uint8) & 0x7) | torch.where(
        q < 0, torch.tensor(8, dtype=torch.uint8), torch.tensor(0, dtype=torch.uint8)
    )


k_block_bytes = BLOCK * NUM_KV * HEAD_DIM          # 131072
v_block_bytes = BLOCK * NUM_KV * (HEAD_DIM // 2)  # 65536
page = k_block_bytes + v_block_bytes

# --- build the two caches ------------------------------------------------
def build_cache(packed):
    cache = torch.zeros(2 * page, dtype=torch.uint8, device="cuda")
    for b in range(2):
        t0 = b * BLOCK
        t1 = min(num_rows, t0 + BLOCK)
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
                        cache[k_off + goff : k_off + goff + 16] = e4m3_bytes(
                            xs / s
                        )
                        goff += 16
                # V row (2/byte fp4 both engines)
                v_off = (
                    (b * page + k_block_bytes if not packed else b * page + k_block_bytes)
                    + (tin * NUM_KV + kv) * (HEAD_DIM // 2)
                )
                for g in range(NUM_GROUPS):
                    s = float(sc_mine[1, b, kv, g].item())
                    xs = Vf[t, kv, g * 16 : g * 16 + 16]
                    nibs = fp4_nib(xs, s)
                    for i in range(8):
                        cache[v_off + g * 8 + i] = nibs[2 * i] | (nibs[2 * i + 1] << 4)
    return cache


def make_roffs(kft2):
    rows = []
    total = 0
    lens = []
    for kv in range(NUM_KV):
        w = 0
        for g in range(NUM_GROUPS):
            w += 8 if kft2[kv, g].item() == 3 else 16
        lens.append((w + 15) // 16 * 16)
    offs = [0]
    for l in lens:
        offs.append(offs[-1] + l)
    return offs


roffs = {}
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
if LAYER == 0:
    query = qall.unsqueeze(0).to(torch.float16).contiguous().cuda()
else:
    query = torch.randn(1, 16, 128, dtype=torch.float16, device="cuda")


def run(roffs_arg, cache):
    out = torch.zeros_like(query)
    torch.ops.psp_kv.psp_attention_enhanced_mixed(
        query, cache, cache, block_tables, ctxs, prec, kft_mine.to("cuda"),
        roffs_arg, offsets, sc_mine.to("cuda"), SOFTMAX_SCALE, NUM_KV,
        HEAD_DIM, -1, out,
    )
    return out


cache_un = build_cache(packed=False)
cache_pk = build_cache(packed=True)
out_un = run(torch.empty(0, dtype=torch.int32, device="cuda"), cache_un)
out_pk = run(roffs_pk, cache_pk)
torch.cuda.synchronize()
diff = (out_un - out_pk).abs()
print("MAXDIFF all:", f"{diff.max().item():.6e}")
for h in range(16):
    d = diff[0, h].max().item()
    flag = "  <-- DIVERGES" if d > 1e-4 else ""
    print(f"  head {h:2d}: {d:.6e}{flag}")
print("un[0,10,:8] =", [f"{v:.4f}" for v in out_un[0, 10, :8].tolist()])
print("pk[0,10,:8] =", [f"{v:.4f}" for v in out_pk[0, 10, :8].tolist()])
