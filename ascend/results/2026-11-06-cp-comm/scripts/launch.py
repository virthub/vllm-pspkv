# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Spawn the two HCCL micro-benchmark ranks and merge their JSON reports.

Run inside the container:
    python -u /bench/launch.py

The parent process imports no NPU library; each rank is a separate python
process (``bench.py``) with MASTER_ADDR=127.0.0.1 and a random free port.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def log(message):
    print(f"[launcher] {message}", flush=True)


def stop(children):
    for child in children:
        if child.poll() is None:
            child.terminate()
    deadline = time.monotonic() + 10.0
    for child in children:
        try:
            child.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def merge(out_dir):
    ranks = []
    for rank in range(int(os.environ.get("MICRO_WORLD", "2"))):
        path = out_dir / f"rank-{rank}.json"
        if not path.exists():
            raise RuntimeError(f"missing {path}")
        ranks.append(json.loads(path.read_text()))
    variant = ranks[0]["meta"].get("variant", "default")
    summary = {
        "variant": variant,
        "ranks": ranks,
        "correctness_all_ok": all(r.get("correctness", {}).get("all_ok", False) for r in ranks),
        "rank_errors": {r["meta"]["rank"]: r.get("errors", {}) for r in ranks},
        "merged_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    latest = out_dir / "summary.json"
    latest.write_text(json.dumps(summary, indent=2, sort_keys=True))
    log(f"wrote {latest}")

    meta = ranks[0]["meta"]
    log(
        "torch={} torch_npu={} device={} variant={} correctness={}".format(
            meta["torch"], meta["torch_npu"], meta["device_name"], variant, summary["correctness_all_ok"]
        )
    )
    for entry in ranks:
        rank = entry["meta"]["rank"]
        errors = entry.get("errors") or {}
        if errors:
            log(f"rank {rank} errors: {errors}")
        for case in entry.get("payload_allgather", []):
            log(
                "rank {} all_gather {:<10s} bytes={:6d} dev_med={:.4f} ms host_med={:.4f} ms "
                "868/call={:.4f} ms".format(
                    rank,
                    case["case"],
                    case["input_bytes"],
                    case["per_call_device"]["median_ms"],
                    case["per_call_host"]["median_ms"],
                    case["batch_868_device_per_call"]["median_ms"],
                )
            )
        ring = entry.get("p2p_ring", {})
        for case in ring.get("cases", []):
            log(
                "rank {} ring {}MiB dev_med={:.4f} ms bw(uni)={:.2f} GB/s".format(
                    rank,
                    case["payload_mib_one_direction"],
                    case["per_call_device"]["median_ms"],
                    case["bandwidth_unidirectional_GBps"],
                )
            )
        overlap = entry.get("async_overlap") or {}
        if overlap and "comm_device" in overlap:
            log(
                "rank {} overlap: comm={:.4f} ms mm={:.4f} ms sum={:.4f} ms "
                "seq={:.4f} ms overlap_same={:.4f} ms overlap_sep={:.4f} ms".format(
                    rank,
                    overlap["comm_device"]["median_ms"],
                    overlap["matmul"]["device"]["median_ms"],
                    overlap["sum_of_parts_ms"],
                    overlap["sequential_device"]["median_ms"],
                    overlap["overlap_same_stream_device"]["median_ms"],
                    overlap["overlap_separate_stream_device"]["median_ms"],
                )
            )
    return summary


def main():
    world = int(os.environ.get("MICRO_WORLD", "2"))
    out_dir = Path(os.environ.get("MICRO_OUT", "/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    children = []
    worker = os.environ.get("MICRO_WORKER", "bench.py")
    # A small stagger avoids two torch_npu device inits racing on the TSD
    # device-subprocess startup (observed as error 507033 on worker03).
    stagger = float(os.environ.get("MICRO_RANK_STAGGER", "2.0"))

    def on_signal(*_):
        stop(children)
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        for rank in range(world):
            env = dict(
                os.environ,
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                WORLD_SIZE=str(world),
                RANK=str(rank),
                LOCAL_RANK=str(rank),
                MICRO_OUT=str(out_dir),
            )
            if rank:
                time.sleep(stagger)
            log(f"start rank {rank} (port {port})")
            children.append(
                subprocess.Popen([sys.executable, "-u", f"/bench/{worker}"], env=env)
            )
        while any(child.poll() is None for child in children):
            for child in children:
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"bench rank failed with exit={child.returncode}")
            time.sleep(0.02)
        if any(child.returncode for child in children):
            raise RuntimeError("a bench rank failed")
        merge(out_dir)
    except Exception as exc:
        (out_dir / "failure.json").write_text(
            json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2)
        )
        stop(children)
        raise
    log("done")


if __name__ == "__main__":
    main()
