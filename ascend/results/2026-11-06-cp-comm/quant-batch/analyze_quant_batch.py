# SPDX-License-Identifier: Apache-2.0
"""FP32 KV vs FP16 KV (quantized) across decode batch sizes, CP=2, 0.6B 2048."""

import json
import pathlib
import sys

BATCHES = (1, 8, 32, 64)
KEYS = ("ttft_seconds", "prefill_seconds", "decode_seconds", "total_seconds")


def main():
    base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "raw")
    out = {"runs": {}, "deltas": {}, "device_b32": {}}
    for batch in BATCHES:
        report = json.loads((base / f"quant-b{batch}" / "summary.json").read_text())
        row = {
            "batch": batch,
            "modes": {
                mode: {k: report["modes"][mode][k] for k in KEYS}
                | {"ring_kv_sent_bytes_all_ranks": report["modes"][mode]["ring_kv_sent_bytes_all_ranks"]}
                for mode in ("fp32", "fp16")
            },
            "tokens_equal_each_round": report["quality"]["generated_tokens_equal_each_round"],
        }
        d = out["deltas"][str(batch)] = {}
        for k in KEYS:
            a, b = row["modes"]["fp32"][k], row["modes"]["fp16"][k]
            d[k] = {
                "fp32_ms": a * 1e3,
                "fp16_ms": b * 1e3,
                "delta_ms": (b - a) * 1e3,
                "delta_pct": 100 * (b - a) / a,
            }
        row["per_request"] = {
            "fp32_total_ms": row["modes"]["fp32"]["total_seconds"] * 1e3 / batch,
            "fp16_total_ms": row["modes"]["fp16"]["total_seconds"] * 1e3 / batch,
            "fp32_decode_step_ms": row["modes"]["fp32"]["decode_seconds"] * 1e3 / 31 / batch,
            "fp16_decode_step_ms": row["modes"]["fp16"]["decode_seconds"] * 1e3 / 31 / batch,
        }
        out["runs"][str(batch)] = row
    print(f"{'batch':>5s} {'mode':>5s} {'ttft':>9s} {'prefill':>9s} {'decode':>9s} {'total':>9s}")
    for batch in BATCHES:
        for mode in ("fp32", "fp16"):
            m = out["runs"][str(batch)]["modes"][mode]
            print(f"{batch:5d} {mode:>5s} {m['ttft_seconds']*1e3:9.2f} {m['prefill_seconds']*1e3:9.2f} {m['decode_seconds']*1e3:9.2f} {m['total_seconds']*1e3:9.2f}")
    print("\nFP16 vs FP32 (negative = quantization faster):")
    for batch in BATCHES:
        d = out["deltas"][str(batch)]
        print(f"  batch {batch:2d}: ttft {d['ttft_seconds']['delta_pct']:+.2f}%  prefill {d['prefill_seconds']['delta_pct']:+.2f}%  "
              f"decode {d['decode_seconds']['delta_pct']:+.2f}%  total {d['total_seconds']['delta_pct']:+.2f}%")
        r = out["runs"][str(batch)]
        print(f"           per-request total {r['per_request']['fp32_total_ms']:.1f} -> {r['per_request']['fp16_total_ms']:.1f} ms; "
              f"decode step/req {r['per_request']['fp32_decode_step_ms']:.2f} -> {r['per_request']['fp16_decode_step_ms']:.2f} ms")
    pathlib.Path("quant-batch-metrics.json").write_text(json.dumps(out, indent=2))
    print("\nwrote quant-batch-metrics.json")


if __name__ == "__main__":
    main()
