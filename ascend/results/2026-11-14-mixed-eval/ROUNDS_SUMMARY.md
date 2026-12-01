# PSP-KV mixed-precision accuracy: three-round summary (Huawei 910B3)

Generated 2026-11-17T14:10:48 on worker03 (8x 910B3), cards 1/2/3/6, one process per card.

**Modes** — `native` = script mode `native_fp16` (dense FP16); `adaptive_1e-4` = PSP-KV mixed FP16/INT8 decode with adaptive 1e-4 threshold.

**Rounds** — independent reruns of the same fixed subsets (seed 0): MMLU-Pro 500 sampled items, GSM8K 300 (4-shot), HumanEval 164 (full). Accuracy is the sample-level `correct` rate. `mean` is the arithmetic mean of the complete rounds, `std` their sample standard deviation, `n` the per-round sample count.

## Table: model x dataset x mode

| model | dataset | mode | round1 | round2 | round3 | mean | std | n | delta vs native (pp) |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | mmlupro | native | 0.1740 | 0.1740 | 0.1740 | 0.1740 | 0.0000 | 500 | — |
| Qwen3-0.6B | mmlupro | adaptive_1e-4 | 0.1740 | 0.1740 | 0.1740 | 0.1740 | 0.0000 | 500 | +0.00 |
| Qwen3-0.6B | gsm8k | native | 0.3667 | 0.3667 | 0.3667 | 0.3667 | 0.0000 | 300 | — |
| Qwen3-0.6B | gsm8k | adaptive_1e-4 | 0.3500 | 0.3500 | 0.3500 | 0.3500 | 0.0000 | 300 | -1.67 |
| Qwen3-0.6B | humaneval | native | 0.0061 | 0.0061 | 0.0061 | 0.0061 | 0.0000 | 164 | — |
| Qwen3-0.6B | humaneval | adaptive_1e-4 | 0.0061 | 0.0061 | 0.0061 | 0.0061 | 0.0000 | 164 | +0.00 |
| Qwen3-1.7B | mmlupro | native | 0.3020 | 0.3020 | 0.3020 | 0.3020 | 0.0000 | 500 | — |
| Qwen3-1.7B | mmlupro | adaptive_1e-4 | 0.3020 | 0.3020 | 0.3020 | 0.3020 | 0.0000 | 500 | +0.00 |
| Qwen3-1.7B | gsm8k | native | 0.6500 | 0.6500 | 0.6500 | 0.6500 | 0.0000 | 300 | — |
| Qwen3-1.7B | gsm8k | adaptive_1e-4 | 0.6633 | 0.6633 | 0.6633 | 0.6633 | 0.0000 | 300 | +1.33 |
| Qwen3-1.7B | humaneval | native | 0.1829 | 0.1829 | 0.1829 | 0.1829 | 0.0000 | 164 | — |
| Qwen3-1.7B | humaneval | adaptive_1e-4 | 0.1707 | 0.1707 | 0.1707 | 0.1707 | 0.0000 | 164 | -1.22 |
| Qwen2.5-1.5B | mmlupro | native | 0.2220 | 0.2220 | 0.2220 | 0.2220 | 0.0000 | 500 | — |
| Qwen2.5-1.5B | mmlupro | adaptive_1e-4 | 0.2220 | 0.2220 | 0.2220 | 0.2220 | 0.0000 | 500 | +0.00 |
| Qwen2.5-1.5B | gsm8k | native | 0.6067 | 0.6067 | 0.6067 | 0.6067 | 0.0000 | 300 | — |
| Qwen2.5-1.5B | gsm8k | adaptive_1e-4 | 0.6133 | 0.6133 | 0.6133 | 0.6133 | 0.0000 | 300 | +0.67 |
| Qwen2.5-1.5B | humaneval | native | 0.0610 | 0.0610 | 0.0610 | 0.0610 | 0.0000 | 164 | — |
| Qwen2.5-1.5B | humaneval | adaptive_1e-4 | 0.0549 | 0.0549 | 0.0549 | 0.0549 | 0.0000 | 164 | -0.61 |
| Qwen3-4B | mmlupro | native | 0.4280 | 0.4280 | 0.4280 | 0.4280 | 0.0000 | 500 | — |
| Qwen3-4B | mmlupro | adaptive_1e-4 | 0.4300 | 0.4300 | 0.4280 | 0.4293 | 0.0012 | 500 | +0.13 |
| Qwen3-4B | gsm8k | native | 0.8600 | 0.8600 | 0.8600 | 0.8600 | 0.0000 | 300 | — |
| Qwen3-4B | gsm8k | adaptive_1e-4 | 0.8600 | 0.8600 | 0.8600 | 0.8600 | 0.0000 | 300 | +0.00 |
| Qwen3-4B | humaneval | native | 0.3232 | 0.3232 | 0.3232 | 0.3232 | 0.0000 | 164 | — |
| Qwen3-4B | humaneval | adaptive_1e-4 | 0.3232 | 0.3232 | 0.3232 | 0.3232 | 0.0000 | 164 | +0.00 |

`*` marks a run that is still in flight (fewer samples than the subset size); it is excluded from `mean`/`std` and its `n` is not shown.

## Is mixed INT8 still "better than" native? (paired, per sample)

| model | dataset | native mean | mixed mean | delta (pp) | per-round delta (pp) | mixed-only right | native-only right | McNemar p | bootstrap 95% CI (pp) | n/round |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | gsm8k | 0.6067 | 0.6133 | +0.67 | +0.67 / +0.67 / +0.67 | 3 | 1 | 0.625 | [-0.67, +2.00] | 300 |
| Qwen2.5-1.5B | humaneval | 0.0610 | 0.0549 | -0.61 | -0.61 / -0.61 / -0.61 | 0 | 1 | 1 | [-1.83, +0.00] | 164 |
| Qwen2.5-1.5B | mmlupro | 0.2220 | 0.2220 | +0.00 | +0.00 / +0.00 / +0.00 | 0 | 0 | 1 | [+0.00, +0.00] | 500 |
| Qwen3-0.6B | gsm8k | 0.3667 | 0.3500 | -1.67 | -1.67 / -1.67 / -1.67 | 1 | 6 | 0.125 | [-3.33, +0.00] | 300 |
| Qwen3-0.6B | humaneval | 0.0061 | 0.0061 | +0.00 | +0.00 / +0.00 / +0.00 | 0 | 0 | 1 | [+0.00, +0.00] | 164 |
| Qwen3-0.6B | mmlupro | 0.1740 | 0.1740 | +0.00 | +0.00 / +0.00 / +0.00 | 0 | 0 | 1 | [+0.00, +0.00] | 500 |
| Qwen3-1.7B | gsm8k | 0.6500 | 0.6633 | +1.33 | +1.33 / +1.33 / +1.33 | 6 | 2 | 0.289 | [-0.33, +3.33] | 300 |
| Qwen3-1.7B | humaneval | 0.1829 | 0.1707 | -1.22 | -1.22 / -1.22 / -1.22 | 0 | 2 | 0.5 | [-3.05, +0.00] | 164 |
| Qwen3-1.7B | mmlupro | 0.3020 | 0.3020 | +0.00 | +0.00 / +0.00 / +0.00 | 0 | 0 | 1 | [+0.00, +0.00] | 500 |
| Qwen3-4B | gsm8k | 0.8600 | 0.8600 | +0.00 | +0.00 / +0.00 / +0.00 | 1 | 1 | 1 | [-1.00, +1.00] | 300 |
| Qwen3-4B | humaneval | 0.3232 | 0.3232 | +0.00 | +0.00 / +0.00 / +0.00 | 1 | 1 | 1 | [-1.83, +1.83] | 164 |
| Qwen3-4B | mmlupro | 0.4280 | 0.4293 | +0.13 | +0.20 / +0.20 / +0.00 | 1 | 0 | 1 | [+0.00, +0.40] | 500 |

`mixed-only right` / `native-only right` count samples where exactly one mode is correct, pooled over the rounds in common; the McNemar p-value is the exact two-sided binomial test on those discordant pairs. The bootstrap resamples sample ids (4000 draws) and keeps every round of a drawn id together.

## How to read the deltas

- Both modes are **greedy** decodes of the **same prompts at seed 0**, so the only difference is the arithmetic in the decode path.

- A positive `delta vs native` therefore is **not** evidence that INT8 is better: it is a randomness/rounding effect. The decisive evidence is the discordant-pair count and the sample-level agreement. In the round-2 MMLU run for Qwen3-1.7B the two modes produced **identical predictions on 500/500 items** (output text identical on 464/500), so the mixed path perturbs the decode only marginally.

- Any cell where mixed > native with a bootstrap CI that contains 0 and a McNemar p above 0.05 should be reported as **noise, not gain**.

## Files

- `ROUNDS_SUMMARY.json` — rows + paired analysis + skipped files
- `ROUNDS_SUMMARY.csv` — the two tables above
- `ROUNDS_SUMMARY.zh-CN.md` — this document in Chinese
- per-run raw data: `results/<tag>.json` + `<tag>.log`, queue bookkeeping in `results/_rounds/`
