"""Emulate the kernel's actual scale semantics and compare with both engines.

The TC kernel applies per-group K scales only to rows containing an fp4 group
(fold path). All-fp8 rows skip the fold and multiply the whole row by the
group-0 scale. This script rebuilds the layer-0 K under those semantics and
recomputes the attention for both engine logs.
"""
import ast
import math
import re
import sys

import torch

BT = [1, 2]


def load_dump(which):
    return torch.load(f"/tmp/ref_l0_{which}.pt")


def parse_step(log, key):
    lines = [line.rstrip("\n") for line in open(log)]
    start = None
    ctx = scale = None
    for i, line in enumerate(lines):
        m = re.search(r"layer=0 bt=(\[\[.*?\]\]) ctx=(\d+) scale=([0-9.e+-]+)", line)
        if m and int(m.group(2)) > 128:
            start, ctx, scale = i, int(m.group(2)), float(m.group(3))
            break
    for line in lines[start + 1 :]:
        if f"[attndump] layer=0 {key}=" in line:
            m = re.search(key + r"=(\[.*?\])", line)
            return torch.tensor(
                [float(x) for x in ast.literal_eval(m.group(1))],
                dtype=torch.float32,
            )
    raise SystemExit(f"{key} missing")


def emulate_kernel(d):
    K = d["K"].clone()  # per-group decoded
    kft = d["kft"]
    sc = d["sc"]
    for t in range(K.shape[0]):
        pb = BT[t // 128]
        for kv in range(8):
            row = kft[pb, kv]
            if (row == 3).any():
                continue  # mixed row: kernel folds per-group scales
            for g in range(8):
                r = sc[pb, kv, 0].item() / sc[pb, kv, g].item()
                K[t, kv, g * 16 : (g + 1) * 16] *= r
    return K


def quant_current(log, d):
    """Quantize the dumped current-token k0/v0 like the writer does."""
    k0 = parse_step(log, "k0")
    v0 = parse_step(log, "v0")
    ctx = None
    for line in open(log):
        m = re.search(r"layer=0 bt=.* ctx=(\d+)", line)
        if m and int(m.group(1)) > 128:
            ctx = int(m.group(1))
            break
    pb2 = BT[(ctx - 1) // 128]
    kft, sc, nb = d["kft"], d["sc"], d["num_blocks"]
    k0q = torch.empty(128, dtype=torch.float32)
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
    v0q = torch.empty(128, dtype=torch.float32)
    for g in range(8):
        s = float(sc[nb + pb2, 0, g].item())
        x = v0[g * 16 : g * 16 + 16]
        q = torch.round(x / s).clamp(-7.0, 7.0)
        v0q[g * 16 : g * 16 + 16] = q * s
    return k0q, v0q


def attention(q0, K, V, k0q, v0q, scale):
    K = torch.cat([K[:, 0, :], k0q.unsqueeze(0)], dim=0)
    V = torch.cat([V[:, 0, :], v0q.unsqueeze(0)], dim=0)
    scores = torch.einsum("d,td->t", q0, K) * scale
    w = torch.softmax(scores, dim=0)
    return torch.einsum("t,td->d", w, V), w


for which in ("packed", "unpacked"):
    log = f"/root/workspace/rf4-{which}.log"
    d = load_dump(which)
    K = emulate_kernel(d)
    q0 = parse_step(log, "q0")
    out0 = parse_step(log, "out0")
    k0q, v0q = quant_current(log, d)
    scale = None
    for line in open(log):
        m = re.search(r"layer=0 bt=.* scale=([0-9.e+-]+)", line)
        if m:
            scale = float(m.group(1))
            break
    ref, w = attention(q0, K, d["V"], k0q, v0q, scale)
    diff = (ref - out0).abs().max().item()
    print(f"{which}: MAXDIFF(emu-kernel vs engine) = {diff:.6f}", flush=True)
    print(f"  REF_FIRST8 {[f'{v:.4f}' for v in ref[:8].tolist()]}", flush=True)
    print(f"  ENG_FIRST8 {[f'{v:.4f}' for v in out0[:8].tolist()]}", flush=True)
