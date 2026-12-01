#!/usr/bin/env python3
import json, math, random, sys
from pathlib import Path

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (max(0.0, c-h), min(1.0, c+h))

def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    # two-sided exact binomial p
    p = sum(math.comb(n, i) for i in range(0, k+1)) / (2**n) * 2
    return min(1.0, p)

def load(path):
    d = json.loads(Path(path).read_text())
    return {str(s["id"]): s for s in d["samples"]}

def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    rows = []
    for ds in ["mmlupro", "gsm8k", "humaneval"]:
        a = load(root / f"native_fp16-{ds}.json")
        b = load(root / f"adaptive_1e-4-{ds}.json")
        ids = sorted(set(a) & set(b))
        n = len(ids)
        ka = sum(bool(a[i].get("correct")) for i in ids)
        kb = sum(bool(b[i].get("correct")) for i in ids)
        both = sum(bool(a[i].get("correct")) and bool(b[i].get("correct")) for i in ids)
        only_a = sum(bool(a[i].get("correct")) and not bool(b[i].get("correct")) for i in ids)
        only_b = sum(not bool(a[i].get("correct")) and bool(b[i].get("correct")) for i in ids)
        ca, cb = wilson(ka, n), wilson(kb, n)
        rows.append(dict(dataset=ds, n=n, native=ka/n if n else 0, mixed=kb/n if n else 0,
                         delta=(kb-ka)/n if n else 0, only_a=only_a, only_b=only_b,
                         native_ci=ca, mixed_ci=cb, mcnemar_p=mcnemar_exact(only_a, only_b)))
    print("| Dataset | N | Native FP16 | Mixed adaptive 1e-4 | Delta (pp) | Native 95% CI | Mixed 95% CI | McNemar p |")
    print("|---|---:|---:|---:|---:|---|---|---:|")
    for r in rows:
        print(f"| {r['dataset']} | {r['n']} | {r['native']*100:.2f}% | {r['mixed']*100:.2f}% | {(r['mixed']-r['native'])*100:+.2f} | "
              f"[{r['native_ci'][0]*100:.1f}, {r['native_ci'][1]*100:.1f}] | [{r['mixed_ci'][0]*100:.1f}, {r['mixed_ci'][1]*100:.1f}] | {r['mcnemar_p']:.4f} |")
    print()
    for r in rows:
        print(f"{r['dataset']}: native={r['native']*100:.2f}% mixed={r['mixed']*100:.2f}% delta={(r['mixed']-r['native'])*100:+.2f}pp "
              f"native_only={r['only_a']} mixed_only={r['only_b']} p={r['mcnemar_p']:.4f}")

if __name__ == "__main__":
    main()
