# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pure-HCCL micro-benchmarks for the Ascend CP communication path.

Two ranks run inside one container (torch.distributed "hccl", physical NPU 0/1).
Every latency is measured with torch.npu.Event on the caller stream; the host
wall time of the same call is recorded next to it so host/device skew is visible.

Covered measurements
--------------------
1. ``all_gather_into_tensor`` for the exact per-layer decode payloads of the CP
   experiment ([8,16,144] 0.6B / [8,32,144] 4B, fp32 and fp16), 200 warmup +
   500 timed calls, plus the sustained time of 868 back-to-back calls.
2. Payload amplification: one gather for 1/2/4/7/14/28 layers at once, with a
   ``t = a + n / BW`` linear fit to separate fixed overhead from bandwidth.
3. P2P ring ``batch_isend_irecv`` of 2/4/8 MiB fp16 tensors (prefill KV shard).
4. Async overlap: ``all_gather_into_tensor(async_op=True)`` together with a
   ~0.6 ms NPU matmul, compared against the sequential sum.
5. Correctness of the small all-gather (sync and async), not only timing.

Run via ``launch.py`` (spawns the two ranks); results are written as
``rank-<r>.json`` under ``MICRO_OUT`` (default ``/results``).
"""

import json
import os
import socket
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist

# The matmul target used by the overlap test (median ~0.5-1.0 ms on 910B3).
OVERLAP_MM_TARGET_MS = 0.6
LAYER_COUNTS = (1, 2, 4, 7, 14, 28)


class Tee:
    """Duplicate stdout/stderr into a per-rank log file (survives container kill)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def pct(values, q):
    vals = sorted(values)
    if not vals:
        return float("nan")
    k = (len(vals) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def stats(values):
    return {
        "n": len(values),
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p10_ms": pct(values, 10),
        "p90_ms": pct(values, 90),
        "min_ms": min(values),
        "max_ms": max(values),
        "stdev_ms": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def new_event():
    return torch.npu.Event(enable_timing=True)


def run_per_call(fn, warmup, iters):
    """Per-call latency: one NPU event pair + one host timer around each call."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    events = [(new_event(), new_event()) for _ in range(iters)]
    host_ms = []
    for start, end in events:
        t0 = time.perf_counter()
        start.record()
        fn()
        end.record()
        host_ms.append((time.perf_counter() - t0) * 1e3)
    torch.npu.synchronize()
    dev_ms = [start.elapsed_time(end) for start, end in events]
    return dev_ms, host_ms


def run_batch(fn, warmup, iters, repeats=3):
    """Sustained time for ``iters`` back-to-back calls, one event pair per repeat."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dev_ms, host_ms = [], []
    for _ in range(repeats):
        start, end = new_event(), new_event()
        t0 = time.perf_counter()
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.npu.synchronize()
        dev_ms.append(start.elapsed_time(end))
        host_ms.append((time.perf_counter() - t0) * 1e3)
    return dev_ms, host_ms


def allgather_case(world, shape, dtype):
    """Build input/output/closure for a rank-local all_gather into world buffers."""
    device = "npu"
    base = torch.randn(shape, dtype=torch.float32, device=device)
    inp = base.to(dtype)
    out = torch.empty((world, *shape), dtype=dtype, device=device)
    out2d = out.flatten(0, 1)

    def fn():
        dist.all_gather_into_tensor(out2d, inp)

    return inp, out, fn


def fit_linear(xs, ys):
    """Least squares fit y = intercept + slope * x; returns ms, ms/byte, GB/s."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    bw_gbps = 1e-6 / slope if slope > 0 else float("inf")
    return {
        "slope_ms_per_byte": slope,
        "intercept_ms": intercept,
        "intercept_us": intercept * 1e3,
        "bandwidth_GBps": bw_gbps,
    }


# --------------------------------------------------------------------------
# 1) correctness of the small all-gather (sync and async)
# --------------------------------------------------------------------------
def test_correctness(world, rank):
    print(f"[rank {rank}] == correctness ==")
    all_ok = True
    cases = []
    for label, shape in (("0.6B", (8, 16, 144)), ("4B", (8, 32, 144))):
        for dtype in (torch.float32, torch.float16):
            numel = shape[0] * shape[1] * shape[2]
            # Values that are exactly representable in both fp32 and fp16.
            pattern = (torch.arange(numel, device="npu", dtype=torch.float32) % 32) / 8.0
            mine = (pattern + rank * 16.0).reshape(shape).to(dtype)
            out = torch.empty((world, *shape), dtype=dtype, device="npu")
            dist.all_gather_into_tensor(out.flatten(0, 1), mine)
            torch.npu.synchronize()
            expected = torch.stack(
                [
                    (pattern + r * 16.0).reshape(shape).to(dtype).float()
                    for r in range(world)
                ]
            )
            sync_diff = (out.float() - expected).abs().max().item()
            sync_ok = torch.equal(
                out.float(), expected
            )  # pure copy must be bit-exact

            out_async = torch.empty_like(out)
            work = dist.all_gather_into_tensor(
                out_async.flatten(0, 1), mine, async_op=True
            )
            work.wait()
            torch.npu.synchronize()
            async_ok = torch.equal(out_async, out)
            ok = bool(sync_ok and async_ok and sync_diff == 0.0)
            all_ok = all_ok and ok
            cases.append(
                {
                    "label": label,
                    "shape": list(shape),
                    "dtype": str(dtype).replace("torch.", ""),
                    "sync_bit_exact": bool(sync_ok),
                    "async_matches_sync": bool(async_ok),
                    "max_abs_diff": sync_diff,
                    "ok": ok,
                }
            )
            print(
                f"[rank {rank}]   {label:5s} {str(dtype).replace('torch.',''):8s} "
                f"bit_exact={sync_ok} async_matches={async_ok} max_abs_diff={sync_diff:g}"
            )
    return {"all_ok": all_ok, "cases": cases}


# --------------------------------------------------------------------------
# 2) exact decode payloads: per-call and sustained 868-call timings
# --------------------------------------------------------------------------
def test_payloads(world, rank):
    print(f"[rank {rank}] == all_gather_into_tensor decode payloads ==")
    cases = []
    for label, shape in (("0.6B", (8, 16, 144)), ("4B", (8, 32, 144))):
        for dtype, tag in ((torch.float32, "fp32"), (torch.float16, "fp16")):
            inp, out, fn = allgather_case(world, shape, dtype)
            input_bytes = inp.numel() * inp.element_size()
            dev, host = run_per_call(fn, warmup=200, iters=500)
            b_dev, b_host = run_batch(fn, warmup=20, iters=868, repeats=3)
            d = stats(dev)
            h = stats(host)
            case = {
                "case": f"{label}/{tag}",
                "label": label,
                "dtype": tag,
                "shape": list(shape),
                "input_bytes": input_bytes,
                "per_call_device": d,
                "per_call_host": h,
                "batch_868_device_total_ms": b_dev,
                "batch_868_device_per_call": stats([v / 868.0 for v in b_dev]),
                "batch_868_host_total_ms": b_host,
                "bandwidth_unidirectional_GBps": input_bytes / (d["median_ms"] / 1e3) / 1e9,
                "device_host_ratio": d["median_ms"] / h["median_ms"] if h["median_ms"] else None,
            }
            cases.append(case)
            print(
                f"[rank {rank}]   {label:5s}/{tag} bytes={input_bytes:6d} "
                f"dev med={d['median_ms']:.4f} p90={d['p90_ms']:.4f} mean={d['mean_ms']:.4f} ms | "
                f"host med={h['median_ms']:.4f} ms | 868x dev/call={case['batch_868_device_per_call']['median_ms']:.4f} ms"
            )
    return cases


# --------------------------------------------------------------------------
# 3) payload amplification: gather several layers' statistics at once
# --------------------------------------------------------------------------
def test_amplification(world, rank):
    print(f"[rank {rank}] == payload amplification (1..28 layers in one gather) ==")
    report = {}
    for label, heads in (("0.6B", 16), ("4B", 32)):
        cases = []
        for layers in LAYER_COUNTS:
            shape = (8 * layers, heads, 144)
            inp, out, fn = allgather_case(world, shape, torch.float32)
            dev, host = run_per_call(fn, warmup=50, iters=200)
            input_bytes = shape[0] * shape[1] * shape[2] * 4
            case = {
                "layers": layers,
                "shape": list(shape),
                "input_bytes": input_bytes,
                "per_call_device": stats(dev),
                "per_call_host": stats(host),
                "bandwidth_unidirectional_GBps": input_bytes
                / (stats(dev)["median_ms"] / 1e3)
                / 1e9,
            }
            cases.append(case)
            print(
                f"[rank {rank}]   {label:4s} layers={layers:2d} bytes={input_bytes:9d} "
                f"dev med={case['per_call_device']['median_ms']:.4f} ms "
                f"bw={case['bandwidth_unidirectional_GBps']:.2f} GB/s"
            )
        fit = fit_linear(
            [c["input_bytes"] for c in cases],
            [c["per_call_device"]["median_ms"] for c in cases],
        )
        incremental = None
        if len(cases) >= 2:
            first, last = cases[0], cases[-1]
            db = last["input_bytes"] - first["input_bytes"]
            dt = (
                last["per_call_device"]["median_ms"]
                - first["per_call_device"]["median_ms"]
            )
            if dt > 0:
                incremental = {
                    "from_layers": first["layers"],
                    "to_layers": last["layers"],
                    "delta_bytes": db,
                    "delta_ms": dt,
                    "bandwidth_GBps": db / (dt / 1e3) / 1e9,
                }
        report[label] = {"cases": cases, "fit": fit, "incremental": incremental}
        print(
            f"[rank {rank}]   fit {label}: t[ms] = {fit['intercept_ms']:.4f} + n / "
            f"{fit['bandwidth_GBps']:.2f} GB/s"
        )
    return report


# --------------------------------------------------------------------------
# 4) P2P ring isend/irecv of prefill KV-shard-sized payloads
# --------------------------------------------------------------------------
def ring_exchange(world, rank, mib, dtype=torch.float16):
    peer = (rank + 1) % world  # world == 2 -> both directions in one batch
    elems = mib * 1024 * 1024 // torch.tensor([], dtype=dtype).element_size()
    send = torch.randn(elems, dtype=torch.float32, device="npu").to(dtype)
    recv = torch.empty(elems, dtype=dtype, device="npu")

    def fn():
        requests = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send, peer),
                dist.P2POp(dist.irecv, recv, peer),
            ]
        )
        for request in requests:
            request.wait()

    return send, recv, fn


def test_ring(world, rank):
    if world != 2:
        return {"skipped": "requires world_size == 2"}
    print(f"[rank {rank}] == P2P ring isend/irecv (fp16, both directions) ==")
    cases = []
    for mib in (2, 4, 8):
        send, recv, fn = ring_exchange(world, rank, mib)
        dev, host = run_per_call(fn, warmup=30, iters=200)
        d = stats(dev)
        h = stats(host)
        one_way_bytes = send.numel() * send.element_size()
        case = {
            "payload_mib_one_direction": mib,
            "payload_bytes_one_direction": one_way_bytes,
            "per_call_device": d,
            "per_call_host": h,
            "bandwidth_unidirectional_GBps": one_way_bytes / (d["median_ms"] / 1e3) / 1e9,
            "bandwidth_bidirectional_GBps": 2 * one_way_bytes / (d["median_ms"] / 1e3) / 1e9,
        }
        cases.append(case)
        print(
            f"[rank {rank}]   {mib} MiB one-way: dev med={d['median_ms']:.4f} "
            f"p90={d['p90_ms']:.4f} ms host med={h['median_ms']:.4f} ms "
            f"bw(uni)={case['bandwidth_unidirectional_GBps']:.2f} GB/s"
        )
    # Correctness of the ring itself: transfer a known ramp and check the peer copy.
    elems = 256 * 1024
    send = (torch.arange(elems, dtype=torch.float32, device="npu") % 256).to(torch.float16)
    recv = torch.empty_like(send)
    requests = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, send, 1 - rank),
            dist.P2POp(dist.irecv, recv, 1 - rank),
        ]
    )
    for request in requests:
        request.wait()
    torch.npu.synchronize()
    expected = ((torch.arange(elems, dtype=torch.float32, device="npu") % 256)).to(
        torch.float16
    )
    ring_ok = bool(torch.equal(recv, expected))
    print(f"[rank {rank}]   ring payload matches peer ramp: {ring_ok}")
    return {"cases": cases, "correctness_ok": ring_ok}


# --------------------------------------------------------------------------
# 5) async overlap: all_gather(async_op=True) vs an NPU matmul
# --------------------------------------------------------------------------
def make_matmul(n, k):
    a = torch.randn((n, k), dtype=torch.float16, device="npu")
    b = torch.randn((k, n), dtype=torch.float16, device="npu")

    def fn():
        return torch.matmul(a, b)

    return a, b, fn


def test_async(world, rank):
    print(f"[rank {rank}] == async overlap: all_gather(async_op=True) + matmul ==")
    shape = (8, 16, 144)
    inp, out, fn_sync = allgather_case(world, shape, torch.float32)
    out2d = out.flatten(0, 1)

    dev_comm, host_comm = run_per_call(fn_sync, warmup=50, iters=200)
    comm_stats = stats(dev_comm)

    # Calibrate matmul shape until its median is close to the 0.5-1.0 ms target.
    candidates = []
    chosen = None
    for n, k in ((2048, 2048), (3072, 3072), (4096, 4096), (5120, 4096)):
        a, b, mm = make_matmul(n, k)
        dev_mm, host_mm = run_per_call(mm, warmup=10, iters=30)
        med = statistics.median(dev_mm)
        candidates.append(
            {"n": n, "k": k, "median_ms": med, **stats(dev_mm), "host_median_ms": statistics.median(host_mm)}
        )
        score = abs(med - OVERLAP_MM_TARGET_MS)
        if chosen is None or score < chosen[0]:
            chosen = (score, n, k, a, b, mm, med)
        del a, b
    _, n, k, a, b, mm, mm_median = chosen
    dev_mm, _ = run_per_call(mm, warmup=20, iters=100)
    mm_stats = stats(dev_mm)
    print(
        f"[rank {rank}]   matmul chosen n={n} k={k} median={mm_stats['median_ms']:.4f} ms; "
        f"all_gather median={comm_stats['median_ms']:.4f} ms"
    )

    # a) sequential: sync gather, then matmul (what the current code effectively does)
    def seq_fn():
        fn_sync()
        return mm()

    dev_seq, host_seq = run_per_call(seq_fn, warmup=30, iters=100)

    # b) overlap on the caller stream with async_op=True
    def overlap_same_fn():
        work = dist.all_gather_into_tensor(out2d, inp, async_op=True)
        product = mm()
        work.wait()
        return product

    dev_same, host_same = run_per_call(overlap_same_fn, warmup=30, iters=100)

    # c) overlap with the collective explicitly enqueued on a separate stream
    comm_stream = torch.npu.Stream()

    def overlap_sep_fn():
        with torch.npu.stream(comm_stream):
            work = dist.all_gather_into_tensor(out2d, inp, async_op=True)
        product = mm()
        work.wait()
        return product

    dev_sep, host_sep = run_per_call(overlap_sep_fn, warmup=30, iters=100)

    # d) enqueue vs wait host cost of a single async call
    enqueue_host, wait_host = [], []
    for _ in range(100):
        t0 = time.perf_counter()
        work = dist.all_gather_into_tensor(out2d, inp, async_op=True)
        t1 = time.perf_counter()
        work.wait()
        t2 = time.perf_counter()
        enqueue_host.append((t1 - t0) * 1e3)
        wait_host.append((t2 - t1) * 1e3)
    torch.npu.synchronize()

    # e) pipelined: keep issuing async gathers (rotating outputs) between matmuls,
    #    only synchronizing at the end, to see whether the host can keep HCCL busy.
    outs = [
        torch.empty((world, *shape), dtype=torch.float32, device="npu")
        for _ in range(4)
    ]
    prod = mm()
    torch.npu.synchronize()
    start, end = new_event(), new_event()
    t0 = time.perf_counter()
    start.record()
    works = []
    for i in range(100):
        works.append(
            dist.all_gather_into_tensor(outs[i % 4].flatten(0, 1), inp, async_op=True)
        )
        prod = mm()
    end.record()
    torch.npu.synchronize()
    pipeline_total_ms = start.elapsed_time(end)
    pipeline_host_ms = (time.perf_counter() - t0) * 1e3
    for work in works:
        work.wait()

    # f) overlap sanity: deterministic payload, must stay bit-exact after the async path
    numel = shape[0] * shape[1] * shape[2]
    pattern = (torch.arange(numel, device="npu", dtype=torch.float32) % 32) / 8.0
    deterministic = (pattern + rank * 16.0).reshape(shape)
    work = dist.all_gather_into_tensor(out2d, deterministic, async_op=True)
    work.wait()
    torch.npu.synchronize()
    expected = torch.stack(
        [(pattern + r * 16.0).reshape(shape) for r in range(world)]
    )
    gather_ok = bool(torch.equal(out2d, expected))

    seq_stats = stats(dev_seq)
    same_stats = stats(dev_same)
    sep_stats = stats(dev_sep)
    sum_ms = comm_stats["median_ms"] + mm_stats["median_ms"]

    def efficiency(overlap_ms):
        floor = min(comm_stats["median_ms"], mm_stats["median_ms"])
        return (sum_ms - overlap_ms) / floor if floor > 0 else float("nan")

    report = {
        "payload_case": "0.6B/fp32 shape=[8,16,144]",
        "comm_device": comm_stats,
        "comm_host": stats(host_comm),
        "matmul": {
            "n": n,
            "k": k,
            "device": mm_stats,
            "candidates": candidates,
        },
        "sequential_device": seq_stats,
        "sequential_host": stats(host_seq),
        "overlap_same_stream_device": same_stats,
        "overlap_same_stream_host": stats(host_same),
        "overlap_separate_stream_device": sep_stats,
        "overlap_separate_stream_host": stats(host_sep),
        "sum_of_parts_ms": sum_ms,
        "overlap_same_stream_efficiency": efficiency(same_stats["median_ms"]),
        "overlap_separate_stream_efficiency": efficiency(sep_stats["median_ms"]),
        "async_enqueue_host_ms": stats(enqueue_host),
        "async_wait_host_ms": stats(wait_host),
        "pipelined_100": {
            "total_device_ms": pipeline_total_ms,
            "per_iter_device_ms": pipeline_total_ms / 100.0,
            "total_host_ms": pipeline_host_ms,
            "per_iter_host_ms": pipeline_host_ms / 100.0,
        },
        "async_gather_correctness_ok": gather_ok,
    }
    print(
        f"[rank {rank}]   sum(comm+mm)={sum_ms:.4f} ms | sequential={seq_stats['median_ms']:.4f} | "
        f"overlap same-stream={same_stats['median_ms']:.4f} | overlap sep-stream={sep_stats['median_ms']:.4f} | "
        f"efficiency same={report['overlap_same_stream_efficiency']:.2%} sep="
        f"{report['overlap_separate_stream_efficiency']:.2%}"
    )
    print(
        f"[rank {rank}]   async enqueue host={stats(enqueue_host)['median_ms']:.4f} ms, "
        f"wait host={stats(wait_host)['median_ms']:.4f} ms, "
        f"pipelined 100 iters dev/iter={pipeline_total_ms / 100.0:.4f} ms"
    )
    return report


def collect_meta(rank, world, local_rank):
    hccl = {
        key: value
        for key, value in os.environ.items()
        if key.startswith(("HCCL", "ASCEND", "PYTORCH_NPU", "TASK_QUEUE"))
    }
    return {
        "rank": rank,
        "world_size": world,
        "local_rank": local_rank,
        "hostname": socket.gethostname(),
        "variant": os.environ.get("MICRO_VARIANT", "default"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device_name": torch.npu.get_device_name(local_rank),
        "device_count": torch.npu.device_count(),
        "env": hccl,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    out_dir = Path(os.environ.get("MICRO_OUT", "/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"rank-{rank}.log"
    log_file = log_path.open("w")
    sys.stdout = Tee(sys.__stdout__, log_file)
    sys.stderr = Tee(sys.__stderr__, log_file)

    last_error = None
    for attempt in range(6):
        try:
            torch.npu.set_device(local_rank)
            last_error = None
            break
        except Exception as exc:  # device init can race with the peer rank's TSD startup
            last_error = exc
            print(f"[rank {rank}] set_device attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(3.0 * (attempt + 1))
    if last_error is not None:
        raise last_error
    meta = collect_meta(rank, world, local_rank)
    print(
        f"[rank {rank}] torch={meta['torch']} torch_npu={meta['torch_npu']} "
        f"device={meta['device_name']} variant={meta['variant']}"
    )
    dist.init_process_group("hccl", rank=rank, world_size=world)
    print(f"[rank {rank}] process group ready (world={world})")

    results = {"meta": meta, "errors": {}}
    for name, fn in (
        ("correctness", test_correctness),
        ("payload_allgather", test_payloads),
        ("amplification", test_amplification),
        ("p2p_ring", test_ring),
        ("async_overlap", test_async),
    ):
        try:
            results[name] = fn(world, rank)
        except Exception as exc:  # keep partial results + full traceback
            traceback.print_exc()
            results["errors"][name] = f"{type(exc).__name__}: {exc}"
        torch.npu.synchronize()

    results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rank_path = out_dir / f"rank-{rank}.json"
    rank_path.write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"[rank {rank}] wrote {rank_path}")
    dist.destroy_process_group()
    log_file.flush()


if __name__ == "__main__":
    main()
