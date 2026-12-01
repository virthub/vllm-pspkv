"""Analytical estimates for running 70B-class models with PSP-KV on 910B3.

Computes KV bytes/token, memory fit vs TP, decode memory-traffic split, and
attention share of prefill FLOPs. Pure arithmetic, no NPU needed.
"""
from __future__ import annotations

GiB = 1024 ** 3
MiB = 1024 ** 2

# weights_gb: on-disk BF16/FP16 weight size (from du -sh on worker03)
MODELS = {
    "Qwen2.5-72B (dense, est.)": dict(weights_gb=145, layers=80, full_layers=80,
                                       kv_heads=8, head_dim=128, hidden=8192,
                                       max_ctx=32768, active_params=72e9, gdn_state_mb=0),
    "HaiRuo-72B (on disk, Qwen2 arch)": dict(weights_gb=136, layers=80, full_layers=80,
                                             kv_heads=8, head_dim=128, hidden=8192,
                                             max_ctx=32768, active_params=72e9, gdn_state_mb=0),
    "DeepSeek-R1-Distill-Llama-70B (on disk)": dict(weights_gb=132, layers=80, full_layers=80,
                                                    kv_heads=8, head_dim=128, hidden=8192,
                                                    max_ctx=131072, active_params=70e9, gdn_state_mb=0),
    "Qwen3-32B (on disk)": dict(weights_gb=62, layers=64, full_layers=64, kv_heads=8,
                                head_dim=128, hidden=5120, max_ctx=40960,
                                active_params=32e9, gdn_state_mb=0),
    "Qwen3.5-35B-A3B (on disk, hybrid MoE)": dict(weights_gb=67, layers=40, full_layers=10,
                                                  kv_heads=2, head_dim=256, hidden=2048,
                                                  max_ctx=262144, active_params=3e9,
                                                  gdn_state_mb=65),
    "Qwen3.5-4B (on disk, hybrid)": dict(weights_gb=8.8, layers=32, full_layers=8,
                                         kv_heads=4, head_dim=256, hidden=2560,
                                         max_ctx=262144, active_params=4e9, gdn_state_mb=0),
}


def kv_token_bytes(m):
    """BF16 K+V bytes per token for the full-attention layers."""
    return 2 * m["full_layers"] * m["kv_heads"] * m["head_dim"] * 2


def kv_gib(m, batch, ctx):
    return kv_token_bytes(m) * batch * ctx / GiB


def decode_split(m, tp, batch, ctx):
    """Per-card bytes read in one decode step (weights + KV + recurrent state)."""
    w = m["weights_gb"] / tp
    kv = kv_gib(m, batch, ctx) / tp
    st = m["gdn_state_mb"] / 1024 / tp
    total = w + kv + st
    return dict(weights=w, kv=kv, state=st, total=total,
                kv_frac=kv / total, kv8_save=0.5 * kv / total)


def min_tp(m, batch, ctx, budget=58.0):
    for tp in (1, 2, 4, 8):
        need = m["weights_gb"] / tp + kv_gib(m, batch, ctx) / tp + m["gdn_state_mb"] / 1024 / tp + 6
        if need <= budget:
            return tp, need
    return None, None


def attn_share(m, ctx):
    """Attention FLOPs / linear FLOPs during prefill (rough, dense attn layers only)."""
    q_dim = m["hidden"]  # dense: hidden == num_heads*head_dim
    flops_attn = 4 * m["full_layers"] * ctx**2 * q_dim
    flops_linear = 2 * m["active_params"] * ctx
    return flops_attn / flops_linear


print("## KV bytes per token (BF16)\n")
for name, m in MODELS.items():
    b = kv_token_bytes(m)
    print(f"- {name}: {b:,} B/token = {b/1024:.1f} KiB/token; "
          f"ctx {m['max_ctx']//1024}K seq = {kv_gib(m,1,m['max_ctx']):.2f} GiB; "
          f"batch8 x {m['max_ctx']//1024}K = {kv_gib(m,8,m['max_ctx']):.2f} GiB")

print("\n## Minimum TP to fit weights + KV (budget 58 GiB/card, +6 GiB runtime)\n")
for name, m in MODELS.items():
    for batch, ctx in ((8, min(32768, m["max_ctx"])), (8, m["max_ctx"])):
        tp, need = min_tp(m, batch, ctx)
        print(f"- {name} batch={batch} ctx={ctx}: TP={tp}, est {need:.1f} GiB/card" if tp else
              f"- {name} batch={batch} ctx={ctx}: does not fit up to TP=8")

print("\n## Decode per-card traffic split (one step, all sequences at ctx tokens)\n")
for name in ("Qwen2.5-72B (dense, est.)", "Qwen3.5-35B-A3B (on disk, hybrid MoE)"):
    m = MODELS[name]
    print(f"### {name}")
    for tp in (4, 8):
        for batch, ctx in ((1, 2048), (8, 2048), (8, 32768), (8, 131072)):
            s = decode_split(m, tp, batch, ctx)
            print(f"- TP={tp} B={batch} ctx={ctx}: weights {s['weights']:.2f} + KV {s['kv']:.2f} "
                  f"+ state {s['state']:.2f} = {s['total']:.2f} GiB; KV {s['kv_frac']*100:.1f}%; "
                  f"FP8-KV saves {s['kv8_save']*100:.1f}% traffic")

print("\n## Attention share of prefill FLOPs (dense full-attention layers)\n")
for name in ("Qwen2.5-72B (dense, est.)", "Qwen3.5-35B-A3B (on disk, hybrid MoE)"):
    m = MODELS[name]
    shares = ", ".join(f"{ctx//1024}K={attn_share(m,ctx)*100:.1f}%"
                       for ctx in (2048, 8192, 32768, 131072) if ctx <= m["max_ctx"])
    print(f"- {name}: {shares}")
