# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Paired teacher-forced decode and free generation on fixed public text.

The source file is downloaded separately and its SHA256 is recorded. These
are diagnostic held-out windows, not the full WikiText or a benchmark score.
Run the server with PSPKV_QUALITY_CONTROL_DIR pointing to the shared directory.
"""

import argparse
import hashlib
import json
import math
import urllib.request
import uuid
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", default="135,1024,8192")
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--short-decode-tokens", type=int, default=128)
    parser.add_argument(
        "--distribution-mode", choices=("none", "record", "compare"), default="none"
    )
    parser.add_argument("--topk", type=int, default=16)
    parser.add_argument("--distribution-stride", type=int, default=32)
    parser.add_argument("--reference-label", default="native-bf16-mode3")
    parser.add_argument(
        "--source-url", default="https://www.gutenberg.org/ebooks/11.txt.utf-8"
    )
    args = parser.parse_args()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(path, payload):
        with opener.open(
            urllib.request.Request(
                f"http://127.0.0.1:{args.port}{path}",
                data=json.dumps({"model": "Qwen/Qwen2.5-7B", **payload}).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=600,
        ) as response:
            return json.load(response)

    args.control.mkdir(parents=True, exist_ok=True)
    plan_path = args.control / "plan.json"
    plan_path.unlink(missing_ok=True)
    (args.control / "disable").unlink(missing_ok=True)
    source = args.text.read_bytes()
    text = source.decode("utf-8")
    if "CHAPTER I." in text:
        text = text[text.index("CHAPTER I.") :]
    tokens = request("/tokenize", {"prompt": text})["tokens"]
    result = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_url": args.source_url,
        "description": "Fixed diagnostic windows; decode-only NLL, partial dataset",
        "decode_tokens": args.decode_tokens,
        "short_decode_tokens": args.short_decode_tokens,
        "distribution_reference": args.reference_label,
        "cases": [],
        "retrieval": [],
        "complete": False,
    }
    try:
        for length in map(int, args.lengths.split(",")):
            for window in range(args.windows):
                offset = 2000 + window * 10000
                count = args.short_decode_tokens if length == 3 else args.decode_tokens
                sample = tokens[offset : offset + length + count]
                assert len(sample) == length + count
                prompt, target = sample[:length], sample[length:]
                case_id = f"{length}-{window}-{uuid.uuid4().hex}"
                plan = {"id": case_id, "tokens": target}
                plan.update(
                    comparison_key=f"{length}-{window}",
                    target_digest=hashlib.sha256(
                        json.dumps([prompt, target]).encode()
                    ).hexdigest(),
                    topk=args.topk,
                    distribution_stride=args.distribution_stride,
                    distribution_mode=args.distribution_mode,
                )
                temporary = args.control / "plan.tmp"
                temporary.write_text(json.dumps(plan))
                temporary.replace(plan_path)
                response = request(
                    "/v1/completions",
                    {
                        "prompt": prompt,
                        "max_tokens": len(target),
                        "temperature": 0,
                        "ignore_eos": True,
                        "seed": 123,
                    },
                )
                plan_path.unlink()
                scores = [
                    json.loads(line)
                    for line in (args.control / "scores.jsonl").read_text().splitlines()
                ]
                scores = [row for row in scores if row["id"] == case_id]
                assert [row["position"] for row in scores] == list(range(len(target)))
                assert [row["target"] for row in scores] == target
                assert response["usage"]["completion_tokens"] == len(target)
                assert all(math.isfinite(row["nll"]) for row in scores)
                free_response = request(
                    "/v1/completions",
                    {
                        "prompt": prompt,
                        "max_tokens": count,
                        "temperature": 0,
                        "ignore_eos": True,
                        "seed": 123,
                        "return_token_ids": True,
                    },
                )["choices"][0]
                free = free_response["text"]
                free_tokens = free_response.get("token_ids")
                if free_tokens is None:
                    free_tokens = request("/tokenize", {"prompt": free})["tokens"]
                grams = Counter(
                    tuple(free_tokens[i : i + 4])
                    for i in range(max(0, len(free_tokens) - 3))
                )
                case = {
                    "input_tokens": length,
                    "window": window,
                    "prompt_ids": prompt,
                    "target_ids": target,
                    "scored_decode_tokens": len(scores) - 1,
                    "scores": scores,
                    "decode_nll": sum(row["nll"] for row in scores[1:])
                    / (len(scores) - 1),
                    "free_text": free,
                    "free_token_ids": free_tokens,
                    "repeated_4gram_fraction": sum(n - 1 for n in grams.values())
                    / max(1, len(free_tokens) - 3),
                }
                case["decode_ppl"] = math.exp(case["decode_nll"])
                result["cases"].append(case)
                args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
                print(length, window, case["decode_ppl"], flush=True)
        # Separate exact-answer checks; these do not contribute to the text
        # likelihood score and do not force any output tokens.
        filler = request(
            "/tokenize",
            {"prompt": "Reference entry: apples, books, trees and rivers.\n" * 3000},
        )["tokens"]
        for length in (135, 8192):
            for fraction in (0.1, 0.5, 0.9):
                key, answer = "lookup_3141", "604219"
                prefix = request(
                    "/tokenize",
                    {
                        "prompt": "Find the value in the records.\n"
                        "Key: example; Value: 123456\nQuestion: example\n"
                        "Answer: 123456\nRecords:\n"
                    },
                )["tokens"]
                needle = request(
                    "/tokenize", {"prompt": f"\nKey: {key}; Value: {answer}\n"}
                )["tokens"]
                suffix = request(
                    "/tokenize", {"prompt": f"\nQuestion: {key}\nAnswer:"}
                )["tokens"]
                spare = length - len(prefix) - len(needle) - len(suffix)
                assert spare >= 0
                before = int(spare * fraction)
                prompt = (
                    prefix
                    + filler[:before]
                    + needle
                    + filler[: spare - before]
                    + suffix
                )
                assert len(prompt) == length
                free = request(
                    "/v1/completions",
                    {"prompt": prompt, "max_tokens": 16, "temperature": 0, "seed": 123},
                )["choices"][0]["text"]
                result["retrieval"].append(
                    {
                        "input_tokens": length,
                        "relative_position": fraction,
                        "expected": answer,
                        "text": free,
                        "exact_answer_in_prefix": free.strip().startswith(answer),
                    }
                )
        result["complete"] = True
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        plan_path.unlink(missing_ok=True)
        (args.control / "disable").touch()


if __name__ == "__main__":
    main()
