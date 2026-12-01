#!/usr/bin/env python3
"""Estimate KV-read time share from the existing Qwen3-1.7B decode trace.

Source trace: vllm-ascend-decode/csrc/attention/pspkv_decode/results/
opt-20261113/profile/full-kernel_details.csv
  - 28-layer INT8 custom decode path, 512-token prompt, 8 decode steps.
  - kernel_details.csv has per-kernel aiv_mte2_time(us) for the Vector engine.
We treat all PagedDecode MTE2 time as KV load (an upper bound; Q/metadata
are negligible), and compare it with the unprofiled decode step time.
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / "vllm-ascend-decode/csrc/attention/pspkv_decode/results/opt-20261113/profile"
OUT = Path(__file__).resolve().parent

L, HKV, D = 28, 8, 128
INT8_BYTES_PER_TOKEN = L * HKV * D * 2 * 1       # K and V, 1 byte
FP16_BYTES_PER_TOKEN = L * HKV * D * 2 * 2
CTX = 512
DECODE_STEPS = 8
# Mixed-report unprofiled 512+64 decode: 63 steps, seconds.
UNPROFILED = {
    "native_fp16": 3.220766 / 63 * 1000,
    "mixed_fp16": 2.472268 / 63 * 1000,
    "fullpage_int8": 2.485285 / 63 * 1000,
    "adaptive_1e-4": 2.586117 / 63 * 1000,
}

rows = list(csv.DictReader((PROFILE / "full-kernel_details.csv").open()))
def agg(substr):
    sel = [r for r in rows if substr in r["Name"]]
    dur = sum(float(r["Duration(us)"]) for r in sel)
    mte2 = sum(float(r["aiv_mte2_time(us)"]) for r in sel)
    vec = sum(float(r["aiv_vec_time(us)"]) for r in sel)
    return dict(count=len(sel), total_us=dur, per_step_us=dur / DECODE_STEPS,
                mte2_us=mte2, mte2_per_step_us=mte2 / DECODE_STEPS,
                mte2_ratio=100 * mte2 / dur if dur else 0.0,
                vec_per_step_us=vec / DECODE_STEPS)

paged = agg("PagedDecode")
merge = agg("MergeDecode")
attention = dict(per_step_us=paged["per_step_us"] + merge["per_step_us"],
                 mte2_per_step_us=paged["mte2_per_step_us"] + merge["mte2_per_step_us"])
step_ms = UNPROFILED["mixed_fp16"]
step_us = step_ms * 1000
kv_int8 = INT8_BYTES_PER_TOKEN * CTX
kv_fp16 = FP16_BYTES_PER_TOKEN * CTX
# Use measured INT8 MTE2 per step as the bandwidth/effective-rate reference.
eff_bw = kv_int8 / (paged["mte2_per_step_us"] * 1e-6)  # B/s
fp16_mte2_est = kv_fp16 / eff_bw * 1e6                 # us
metrics = dict(
    model="Qwen3-1.7B", layers=L, kv_heads=HKV, head_dim=D, ctx=CTX,
    decode_steps=DECODE_STEPS,
    paged_decode=paged, merge_decode=merge, attention=attention,
    unprofiled_step_ms=UNPROFILED,
    kv_bytes_int8=kv_int8, kv_bytes_fp16=kv_fp16,
    effective_bw_gbps=eff_bw / 1e9,
    fp16_mte2_est_us=fp16_mte2_est,
    shares={
        "paged_mte2_pct_of_step": 100 * paged["mte2_per_step_us"] / step_us,
        "attention_pct_of_step": 100 * attention["per_step_us"] / step_us,
        "kv_half_save_pct_step": 100 * (paged["mte2_per_step_us"] / 2) / step_us,
        "kv_eliminate_pct_step": 100 * paged["mte2_per_step_us"] / step_us,
    },
)
# Correct compute share: decode computing from step_trace_time full-prefill / 8
prefill = 17786.136
full = 58259.996
compute = (full - prefill) / DECODE_STEPS
metrics["decode_compute_ms"] = compute / 1000
metrics["shares"]["paged_mte2_pct_of_compute"] = 100 * paged["mte2_per_step_us"] / compute
metrics["shares"]["attention_pct_of_compute"] = 100 * attention["per_step_us"] / compute
metrics["scaling"] = []
for c in (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
    b = INT8_BYTES_PER_TOKEN * c
    t = b / eff_bw * 1e6
    metrics["scaling"].append(dict(ctx=c, int8_MB=b/1e6, t_us=t,
                                   pct_step=100*t/step_us,
                                   half_save_pct=100*(t/2)/step_us))
(OUT / "kv-transfer-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
