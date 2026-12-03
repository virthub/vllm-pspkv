"""Variant-B (fold-skip) reference done right: all-fp8 rows — INCLUDING the
current decode token's row — use the group-0 scale for every group.
"""
import ast
import math
import re
import sys

import torch

BT = [1, 2]


def load_dump(which):
    return torch.load(f"/tmp/ref_l0_{which}.pt")


def step(lines):
    for i, line in enumerate(lines):
        m = re.search(r"layer=0 bt=(\[\[.*?\]\]) ctx=(\d+) scale=([0-9.e+-]+)", line)
        if m and int(m.group(2)) > 128:
            return i, ast.literal_eval(m.group(1))[0], int(m.group(2)), float(m.group(3))
    raise SystemExit("no real step")


def parse_after(lines, start, key):
    for line in lines[start + 1 :]:
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            return torch.tensor(
                [float(x) for x in ast.literal_eval(m.group(1))],
                dtype=torch.float32,
            )
    raise SystemExit(f"{key} missing")


def quant_current(lines, start, d, ctx):
    k0 = parse_after(lines, start, "k0")
    v0 = parse_after(lines, start, "v0")
    pb2 = BT[(ctx - 1) // 128]
    kft, sc, nb = d["kft"], d["sc"], d["num_blocks"]
    k0q = torch.empty(128)
    for g in range(8):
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
    for g in range(8):
        s = float(sc[nb + pb2, 0, g].item())
        x = v0[g * 16 : g * 16 + 16]
        q = torch.round(x / s).clamp(-7.0, 7.0)
        v0q[g * 16 : g * 16 + 16] = q * s
    return k0q, v0q, pb2


which = sys.argv[1]
log = f"/root/workspace/rf7-{which}.log"
lines = [line.rstrip("\n") for line in open(log)]
start, bt, ctx, scale = step(lines)
q0 = parse_after(lines, start, "q0")
out0 = parse_after(lines, start, "out0")
d = load_dump(which)
k0q, v0q, pb2 = quant_current(lines, start, d, ctx)
kft, sc = d["kft"], d["sc"]

# Full K including the current-token row (kv=0 only; other heads unused).
Kfull = torch.zeros(ctx, 8, 128)
Kfull[:205] = d["K"]
Kfull[205, 0] = k0q

for variant in ("A", "B"):
    K = Kfull.clone()
    if variant == "B":
        for t in range(ctx):
            pb = BT[t // 128]
            for kv in range(8):
                row = kft[pb, kv]
                if (row == 3).any():
                    continue
                for g in range(8):
                    r = sc[pb, kv, 0].item() / sc[pb, kv, g].item()
                    K[t, kv, g * 16 : (g + 1) * 16] *= r
    V = torch.cat([d["V"][:, 0, :], v0q.unsqueeze(0)], dim=0)
    scores = torch.einsum("d,td->t", q0, K[:, 0, :]) * scale
    w = torch.softmax(scores, dim=0)
    ref = torch.einsum("t,td->d", w, V)
    diff = (ref - out0).abs()
    print(f"{which} variant {variant}: MAXDIFF {diff.max().item():.6f} "
          f"MAXW {w.max().item():.4f}")
    print(f"  REF_FIRST8 {[f'{v:.4f}' for v in ref[:8].tolist()]}")
    print(f"  ENG_FIRST8 {[f'{v:.4f}' for v in out0[:8].tolist()]}")
    print("  per-16d maxdiff:",
          [f"{diff[g*16:(g+1)*16].max().item():.4f}" for g in range(8)])
