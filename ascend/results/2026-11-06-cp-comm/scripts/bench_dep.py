# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Pipeline-context micro-benchmark: does the decode all-gather stay ~0.15 ms
when it sits inside a layer chain with real NPU matmul compute?

The CP decode loop per layer is:  fused attention (compute) -> all_gather of
statistics -> merge.  A pure collective micro-benchmark only measures the
isolated cost.  This script repeats the collective 28 times inside a
matmul -> gather -> matmul sequence (31 steps, i.e. the 0.6B decode shape) and
reports the per-call exposed time with NPU events, exactly like the in-situ
profiler does.  It also measures the host-side cost of the per-call buffer
allocation that the CP code performs.

Run through launch.py with MICRO_WORKER=bench_dep.py.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench  # noqa: E402  (local module: Tee, stats, new_event, run_per_call)

SHAPE = (8, 16, 144)  # 0.6B per-layer statistics, fp16 = 36,864 B
STEPS = 31
LAYERS = 28


def set_device_with_retry(rank, local_rank):
    last = None
    for attempt in range(6):
        try:
            torch.npu.set_device(local_rank)
            return
        except Exception as exc:  # device init can race with the peer rank's TSD startup
            last = exc
            print(f"[rank {rank}] set_device attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(3.0 * (attempt + 1))
    raise last


def measure_dependent_gathers(mm_fn, stats_fn, out2d, warmup, iters):
    """NPU event pair around the gather only, enqueued after the compute."""
    for _ in range(warmup):
        dist.all_gather_into_tensor(out2d, stats_fn(mm_fn()))
    torch.npu.synchronize()
    events = [(bench.new_event(), bench.new_event()) for _ in range(iters)]
    host_enqueue, host_gather = [], []
    for index in range(iters):
        compute = mm_fn()
        stats = stats_fn(compute)
        t0 = time.perf_counter()
        events[index][0].record()
        t1 = time.perf_counter()
        dist.all_gather_into_tensor(out2d, stats)
        t2 = time.perf_counter()
        events[index][1].record()
        host_enqueue.append((t1 - t0) * 1e3)
        host_gather.append((t2 - t1) * 1e3)
    torch.npu.synchronize()
    dev = [start.elapsed_time(end) for start, end in events]
    return dev, host_enqueue, host_gather


def chain_of_layers(mm_fn, stats_fn, out, fresh_out, world, steps=STEPS, layers=LAYERS):
    """31 steps x 28 layers of matmul -> gather, per-call NPU events, like in-situ."""
    out2d = out.flatten(0, 1)
    torch.npu.synchronize()
    total = steps * layers
    events = [(bench.new_event(), bench.new_event()) for _ in range(total)]
    step_events = [(bench.new_event(), bench.new_event()) for _ in range(steps)]
    host_alloc = []
    index = 0
    for step in range(steps):
        step_events[step][0].record()
        for _ in range(layers):
            compute = mm_fn()
            stats = stats_fn(compute)
            if fresh_out:
                t0 = time.perf_counter()
                target = torch.empty((world, *SHAPE), dtype=torch.float16, device="npu")
                host_alloc.append((time.perf_counter() - t0) * 1e3)
                target2d = target.flatten(0, 1)
            else:
                target2d = out2d
            start, end = events[index]
            index += 1
            start.record()
            dist.all_gather_into_tensor(target2d, stats)
            end.record()
        step_events[step][1].record()
    torch.npu.synchronize()
    dev = [start.elapsed_time(end) for start, end in events]
    step_ms = [start.elapsed_time(end) for start, end in step_events]
    return dev, step_ms, host_alloc


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    out_dir = Path(os.environ.get("MICRO_OUT", "/results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / f"rank-{rank}.log").open("w")
    sys.stdout = bench.Tee(sys.__stdout__, log_file)
    sys.stderr = bench.Tee(sys.__stderr__, log_file)

    set_device_with_retry(rank, local_rank)
    meta = {
        "rank": rank,
        "world_size": world,
        "local_rank": local_rank,
        "hostname": socket.gethostname(),
        "variant": os.environ.get("MICRO_VARIANT", "dep"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "device_name": torch.npu.get_device_name(local_rank),
        "worker": "bench_dep.py",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("HCCL", "ASCEND", "PYTORCH_NPU"))},
    }
    dist.init_process_group("hccl", rank=rank, world_size=world)
    print(f"[rank {rank}] pipeline dependency test ready (world={world})", flush=True)

    results = {"meta": meta, "errors": {}}
    try:
        element_count = SHAPE[0] * SHAPE[1] * SHAPE[2]
        inp = torch.randn(SHAPE, dtype=torch.float16, device="npu")
        out = torch.empty((world, *SHAPE), dtype=torch.float16, device="npu")
        out2d = out.flatten(0, 1)

        # 0) isolated baseline
        def gather_fn():
            dist.all_gather_into_tensor(out2d, inp)

        dev_iso, host_iso = bench.run_per_call(gather_fn, warmup=200, iters=500)
        results["isolated_gather"] = {
            "device": bench.stats(dev_iso),
            "host": bench.stats(host_iso),
        }
        print(
            f"[rank {rank}] isolated gather median={bench.stats(dev_iso)['median_ms']:.4f} ms",
            flush=True,
        )

        # 1) matmul calibrated to ~0.5 ms (the in-situ per-layer compute scale)
        a = torch.randn((4096, 4096), dtype=torch.float16, device="npu")
        b = torch.randn((4096, 4096), dtype=torch.float16, device="npu")

        def mm_fn():
            return torch.matmul(a, b)

        dev_mm, host_mm = bench.run_per_call(mm_fn, warmup=20, iters=100)
        results["matmul"] = {"device": bench.stats(dev_mm), "host": bench.stats(host_mm)}
        print(
            f"[rank {rank}] matmul median={bench.stats(dev_mm)['median_ms']:.4f} ms",
            flush=True,
        )

        def stats_fn(compute):
            return compute.reshape(-1)[:element_count].view(SHAPE)

        # 2) gather enqueued right after the matmul that produces its input
        dev_dep, host_enq, host_gather = measure_dependent_gathers(
            mm_fn, stats_fn, out2d, warmup=50, iters=300
        )
        results["dependent_gather"] = {
            "device": bench.stats(dev_dep),
            "host_enqueue": bench.stats(host_enq),
            "host_gather_call": bench.stats(host_gather),
        }
        print(
            f"[rank {rank}] dependent gather median={bench.stats(dev_dep)['median_ms']:.4f} ms "
            f"(host enqueue {bench.stats(host_enq)['median_ms']:.4f} + call "
            f"{bench.stats(host_gather)['median_ms']:.4f} ms)",
            flush=True,
        )

        # 3) 31 steps x 28 layers chain, per-call events (mimics the in-situ decode loop)
        dev_chain, step_ms, _ = chain_of_layers(mm_fn, stats_fn, out, fresh_out=False, world=world)
        results["chain_preallocated"] = {
            "per_call_device": bench.stats(dev_chain),
            "step_total_device": bench.stats(step_ms),
            "per_step_gather_sum_ms": sum(statistics.fmean(dev_chain) * LAYERS for _ in step_ms),
        }
        print(
            f"[rank {rank}] chain prealloc: gather/call median={bench.stats(dev_chain)['median_ms']:.4f} ms, "
            f"gather sum/step={bench.stats(dev_chain)['mean_ms'] * LAYERS:.4f} ms, "
            f"step total median={bench.stats(step_ms)['median_ms']:.4f} ms",
            flush=True,
        )

        # 4) same chain, but a fresh 147 KB output buffer allocated per call like the CP code
        dev_chain2, step_ms2, host_alloc = chain_of_layers(
            mm_fn, stats_fn, out, fresh_out=True, world=world
        )
        results["chain_fresh_output"] = {
            "per_call_device": bench.stats(dev_chain2),
            "step_total_device": bench.stats(step_ms2),
            "host_alloc_per_call": bench.stats(host_alloc),
        }
        print(
            f"[rank {rank}] chain fresh-out: gather/call median={bench.stats(dev_chain2)['median_ms']:.4f} ms, "
            f"step total median={bench.stats(step_ms2)['median_ms']:.4f} ms, "
            f"host alloc/call median={bench.stats(host_alloc)['median_ms']:.4f} ms",
            flush=True,
        )
    except Exception as exc:
        traceback.print_exc()
        results["errors"]["pipeline"] = f"{type(exc).__name__}: {exc}"

    results["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (out_dir / f"rank-{rank}.json").write_text(json.dumps(results, indent=2, sort_keys=True))
    print(f"[rank {rank}] wrote {out_dir / f'rank-{rank}.json'}", flush=True)
    dist.destroy_process_group()
    log_file.flush()


if __name__ == "__main__":
    main()
