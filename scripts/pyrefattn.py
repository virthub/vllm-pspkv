import ast
import math
import re
import sys

import torch

which = sys.argv[1]  # packed / unpacked
log = sys.argv[2]    # the engine log with the layer-0 dump

d = torch.load(f"/tmp/ref_l0_{which}.pt")
Kp = d["K"]  # [num_prompt, 8, 128] fp32
Vp = d["V"]


def parse_line(key):
    for line in open(log):
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            if m:
                return [float(x) for x in ast.literal_eval(m.group(1))]
    raise SystemExit(f"{key} not found in {log}")


# The log's first layer-0 dumps come from a ctx<=128 warmup pass over
# uninitialized cache. Locate the first real decode step (ctx > 128) and take
# its q0/k0/v0/out0 lines (the four lines that follow the bt/ctx header).
lines = [line.rstrip("\n") for line in open(log)]
start = None
bt, ctx, scale = None, None, None
for i, line in enumerate(lines):
    m = re.search(r"layer=0 bt=(\[\[.*?\]\]) ctx=(\d+) scale=([0-9.e+-]+)", line)
    if m and int(m.group(2)) > 128:
        start = i
        bt = ast.literal_eval(m.group(1))[0]
        ctx = int(m.group(2))
        scale = float(m.group(3))
        break
assert start is not None, "no real-decode layer=0 bt/ctx line found"


def parse_after(key):
    for line in lines[start + 1 :]:
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            if m:
                return [float(x) for x in ast.literal_eval(m.group(1))]
    raise SystemExit(f"{key} not found after line {start}")


q0 = torch.tensor(parse_after("q0"), dtype=torch.float32)
k0 = torch.tensor(parse_after("k0"), dtype=torch.float32)
v0 = torch.tensor(parse_after("v0"), dtype=torch.float32)
out0 = torch.tensor(parse_after("out0"), dtype=torch.float32)

num_prompt = ctx - 1
assert Kp.shape[0] == num_prompt, (Kp.shape, num_prompt)

# Quantize the current token's K/V row exactly like quantize_single_token*
# does: the block's stored per-group formats and scales, RNE rounding.
pb2 = bt[(ctx - 1) // 128]
kft2 = d.get("kft")  # [blocks, kv, groups]
if kft2 is None:
    raise SystemExit("ref dump lacks kft; rerun the corrected pyref.py")
sc = d["sc"]
num_blocks = d["num_blocks"]

k0q = torch.empty(128, dtype=torch.float32)
for g in range(8):
    fmt = int(kft2[pb2, 0, g].item())
    s = float(sc[pb2, 0, g].item())
    x = k0[g * 16 : g * 16 + 16]
    if fmt == 3:
        q = torch.round(x / s).clamp(-7.0, 7.0)
        k0q[g * 16 : g * 16 + 16] = q * s
    else:
        y = (x / s).to(torch.float8_e4m3fn).to(torch.float32)
        k0q[g * 16 : g * 16 + 16] = y * s
v0q = torch.empty(128, dtype=torch.float32)
for g in range(8):
    s = float(sc[num_blocks + pb2, 0, g].item())
    x = v0[g * 16 : g * 16 + 16]
    q = torch.round(x / s).clamp(-7.0, 7.0)
    v0q[g * 16 : g * 16 + 16] = q * s

K = torch.cat([Kp[:, 0, :], k0q.unsqueeze(0)], dim=0)  # [ctx, 128]
V = torch.cat([Vp[:, 0, :], v0q.unsqueeze(0)], dim=0)
scores = torch.einsum("d,td->t", q0, K) * scale
w = torch.softmax(scores, dim=0)
ref = torch.einsum("t,td->d", w, V)
diff = (ref - out0).abs().max().item()
print("REF_FIRST8:", [f"{v:.4f}" for v in ref[:8].tolist()], flush=True)
print("ENG_FIRST8:", [f"{v:.4f}" for v in out0[:8].tolist()], flush=True)
print("MAXDIFF:", f"{diff:.6f}", flush=True)
print(
    "REF_SUM:", f"{ref.sum().item():.6f}",
    "ENG_SUM:", f"{out0.sum().item():.6f}",
    flush=True,
)
print("MAXW:", f"{w.max().item():.6f}", flush=True)
