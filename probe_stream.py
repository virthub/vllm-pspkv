#!/usr/bin/env python3
"""Probe the PD proxy: check streaming behaviour + steady-state latency."""
import json
import sys
import time
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18081/v1/completions"
MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "[0] " + "The quick brown fox jumps over the lazy dog. " * 55


def post(body, timeout=300):
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ctype = r.headers.get("Content-Type")
        raw = r.read()
    return time.time() - t0, ctype, raw


# 1) streaming probe
try:
    dt, ctype, raw = post(
        {
            "model": MODEL,
            "prompt": PROMPT,
            "max_tokens": 8,
            "temperature": 0.0,
            "ignore_eos": True,
            "seed": 0,
            "stream": True,
        }
    )
    body = raw.decode("utf-8", "ignore")
    print("STREAM elapsed=%.3fs ctype=%s bytes=%d" % (dt, ctype, len(raw)))
    print("STREAM first300=%r" % body[:300])
    print("STREAM lines=%d" % body.count("\n"))
except Exception as e:  # noqa: BLE001
    print("STREAM FAIL %s: %s" % (type(e).__name__, e))

# 2) non-stream steady-state (3 requests)
for i in range(3):
    try:
        dt, ctype, raw = post(
            {
                "model": MODEL,
                "prompt": PROMPT,
                "max_tokens": 64,
                "temperature": 0.0,
                "ignore_eos": True,
                "seed": 0,
            }
        )
        j = json.loads(raw)
        print(
            "NONSTREAM r%d elapsed=%.3fs usage=%s text0=%r"
            % (i, dt, j.get("usage"), (j["choices"][0]["text"] or "")[:24])
        )
    except Exception as e:  # noqa: BLE001
        print("NONSTREAM r%d FAIL %s: %s" % (i, type(e).__name__, e))
