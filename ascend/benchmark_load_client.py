# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Concurrent completion waves with explicit prompt lengths and SSE timings."""

# Each wave joins its workers before advancing to the next fixture.
# ruff: noqa: B023

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path

import regex as re


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--text", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cases",
        default="8192:1,8192:4,8192:16,8192:32,32640:1,32640:4,32640:16,32640:32",
    )
    p.add_argument("--output-tokens", type=int, default=64)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--extra-decode-tokens", type=int, default=512)
    args = p.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    model = "Qwen/Qwen2.5-7B"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, payload):
        req = urllib.request.Request(
            base + path,
            data=json.dumps({"model": model, **payload}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=900) as response:
            return json.load(response)

    tokens = call("/tokenize", {"prompt": args.text.read_text()})["tokens"]
    cases = [
        (*map(int, x.split(":")), args.output_tokens) for x in args.cases.split(",")
    ]
    if args.extra_decode_tokens and any(l == 8192 and b == 32 for l, b, _ in cases):
        cases.append((8192, 32, args.extra_decode_tokens))
    canonical_cases = [
        (8192, 1),
        (8192, 4),
        (8192, 16),
        (8192, 32),
        (32640, 1),
        (32640, 4),
        (32640, 16),
        (32640, 32),
        (65408, 1),
        (65408, 2),
        (130944, 1),
        (130944, 2),
    ]
    result = {
        "scope": __doc__,
        "cases": [],
        "complete": False,
        "output_tokens": args.output_tokens,
        "rounds": args.rounds,
    }
    # Warm decode/HTTP without caching any test prefix.
    call(
        "/v1/completions",
        {
            "prompt": [151643, 1234, 5678],
            "max_tokens": 8,
            "temperature": 0,
            "ignore_eos": True,
        },
    )
    for case_index, (length, concurrency, decode_tokens) in enumerate(cases):
        # Keep identical codes when an AOT run selects a subset of the matrix.
        if (length, concurrency) in canonical_cases:
            case_index = canonical_cases.index((length, concurrency))
        if decode_tokens != args.output_tokens:
            case_index = 12
        payloads, answers = [], []
        for index in range(concurrency):
            answer = str(700001 + index * 103 + case_index * 1009)
            needle = call(
                "/tokenize",
                {"prompt": f"\nThe access code for document {index} is {answer}.\n"},
            )["tokens"]
            suffix = call(
                "/tokenize",
                {
                    "prompt": (
                        f"\nQuestion: What is the access code for document {index}?"
                        "\nAnswer: "
                    )
                },
            )["tokens"]
            # Different offsets give each request a distinct document.
            count = length - len(needle) - len(suffix)
            source = (tokens * ((count + index * 97) // len(tokens) + 2))[index * 97 :][
                :count
            ]
            split = len(source) // 2
            prompt = source[:split] + needle + source[split:] + suffix
            assert len(prompt) == length
            payloads.append(
                json.dumps(
                    {
                        "model": model,
                        "prompt": prompt,
                        "max_tokens": decode_tokens,
                        "temperature": 0,
                        "seed": 123,
                        "ignore_eos": True,
                        "stream": True,
                        "return_token_ids": True,
                        "stream_options": {"include_usage": True},
                    }
                ).encode()
            )
            answers.append(answer)
        for repeat in range(args.rounds):
            barrier = threading.Barrier(concurrency)
            finished = threading.Event()
            metrics = []

            def observe():
                while not finished.is_set():
                    try:
                        with opener.open(base + "/metrics", timeout=3) as response:
                            text = response.read().decode()
                        row = {"time": time.perf_counter()}
                        for key in (
                            "num_requests_running",
                            "num_requests_waiting",
                            "num_preemptions_total",
                        ):
                            found = re.findall(
                                r"^vllm:" + key + r"(?:\{[^\n]*\})?\s+([\d.eE+-]+)",
                                text,
                                re.M,
                            )
                            row[key] = sum(map(float, found))
                        metrics.append(row)
                    except Exception:
                        pass
                    finished.wait(0.25)

            observer = threading.Thread(target=observe, daemon=True)
            observer.start()

            def complete(index):
                req = urllib.request.Request(
                    base + "/v1/completions",
                    data=payloads[index],
                    headers={"Content-Type": "application/json"},
                )
                barrier.wait()
                start = time.perf_counter()
                first, last, usage, text = None, None, None, ""
                events = []
                with opener.open(req, timeout=900) as response:
                    for line in response:
                        if not line.startswith(b"data: "):
                            continue
                        body = line[6:].strip()
                        if body == b"[DONE]":
                            break
                        item = json.loads(body)
                        usage = item.get("usage") or usage
                        choices = item.get("choices", [])
                        fragment = choices[0].get("text", "") if choices else ""
                        ids = choices[0].get("token_ids") if choices else None
                        if ids:
                            now = time.perf_counter()
                            first = first if first is not None else now
                            last = now
                            events.append({"time": now, "tokens": len(ids)})
                        text += fragment
                end = time.perf_counter()
                assert usage and usage["prompt_tokens"] == length
                assert usage["completion_tokens"] == decode_tokens
                assert first is not None
                assert sum(e["tokens"] for e in events) == decode_tokens
                return {
                    "request": index,
                    "start": start,
                    "end": end,
                    "seconds": end - start,
                    "first_token_time": first,
                    "last_token_time": last,
                    "token_events": events,
                    "ttft_ms": (first - start) * 1000,
                    "tpot_ms": (last - first) * 1000 / (decode_tokens - 1),
                    "usage": usage,
                    "text": text,
                    "expected_code": answers[index],
                    "answer_in_prefix": answers[index] in text[:64],
                }

            try:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=concurrency
                ) as pool:
                    requests = list(pool.map(complete, range(concurrency)))
            finally:
                finished.set()
                observer.join(timeout=4)
            wall = max(x["end"] for x in requests) - min(x["start"] for x in requests)
            tail_start = max(r["first_token_time"] for r in requests)
            tail_end = max(r["last_token_time"] for r in requests)
            tail_tokens = sum(
                e["tokens"]
                for r in requests
                for e in r["token_events"]
                if e["time"] > tail_start
            )
            row = {
                "decode_tail_seconds": tail_end - tail_start,
                "decode_tail_tokens": tail_tokens,
                "decode_tail_tokens_per_second": tail_tokens / (tail_end - tail_start),
                "active_requests_at_tail_start": sum(
                    r["last_token_time"] > tail_start for r in requests
                ),
                "prompt_tokens": length,
                "output_tokens": decode_tokens,
                "concurrency": concurrency,
                "round": repeat,
                "wave_seconds": wall,
                "output_tokens_per_second": concurrency * decode_tokens / wall,
                "peak_running_sampled": max(
                    (r.get("num_requests_running", 0) for r in metrics), default=0
                ),
                "peak_waiting_sampled": max(
                    (r.get("num_requests_waiting", 0) for r in metrics), default=0
                ),
                "metrics": metrics,
                "requests": requests,
            }
            result["cases"].append(row)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print(
                length,
                concurrency,
                round(wall, 3),
                round(row["output_tokens_per_second"], 2),
                "correct",
                sum(r["answer_in_prefix"] for r in requests),
                flush=True,
            )
    result["complete"] = True
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
