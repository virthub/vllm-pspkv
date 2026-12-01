#!/usr/bin/env python
"""E05 engine smoke: can a real model request run on the PSP-KV CUDA path?

The script records, stage by stage, how far a vLLM request gets when the
attention backend is PSP_KV.  A stage that raises is reported with the exact
exception type/message and a trimmed traceback -- that is the evidence, not a
failure of the harness.

Stages
------
S1  environment: torch/CUDA/device/compute capability
S2  LLM construction with attention_backend=PSP_KV
S3  first generate() request (greedy, 8 tokens)
S4  same request on the native backend (reference output text)
S5  repeated request on PSP_KV (does the compressed history get re-read?)

Usage:
  python e05_engine_smoke.py --model /path/to/Qwen3-1.7B --json report.json
"""

import argparse
import json
import time
import traceback
from pathlib import Path

RECORDS = []


def record(stage, status, **kw):
    rec = {"stage": stage, "status": status}
    for k, v in kw.items():
        if isinstance(v, BaseException):
            v = f"{type(v).__name__}: {v}"
        rec[k] = v
    RECORDS.append(rec)
    print(json.dumps(rec, ensure_ascii=False, sort_keys=True), flush=True)
    return rec


def trim_tb(exc, limit=12):
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return "".join(tb[-limit:])[-4000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--max-model-len", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.60)
    ap.add_argument("--enforce-eager", action="store_true", default=True)
    args = ap.parse_args()

    out = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": args.model,
        "config": {
            "max_model_len": args.max_model_len,
            "max_tokens": args.max_tokens,
            "gpu_memory_utilization": args.gpu_mem,
            "enforce_eager": args.enforce_eager,
        },
        "records": RECORDS,
    }

    # ---- S1 environment -------------------------------------------------
    try:
        import torch
        ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if ok else None
        cap = torch.cuda.get_device_capability(0) if ok else None
        props = torch.cuda.get_device_properties(0) if ok else None
        record(
            "S1.environment",
            "PASS" if ok else "FAIL",
            torch=torch.__version__,
            cuda_available=ok,
            device=dev,
            capability=list(cap) if cap else None,
            total_memory_mib=round(props.total_memory / 2**20) if props else None,
            arch_list=torch.cuda.get_arch_list() if ok else None,
        )
        if not ok:
            raise RuntimeError("CUDA is not available")
    except BaseException as e:  # noqa: BLE001
        record("S1.environment", "ERROR", error=e, traceback=trim_tb(e))
        out["records"] = RECORDS
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        return 1

    from vllm import LLM, SamplingParams

    sampling = SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    prompts = ["The capital of France is"]

    def build(backend, kv_dtype):
        return LLM(
            model=args.model,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_mem,
            enforce_eager=args.enforce_eager,
            kv_cache_dtype=kv_dtype,
            attention_backend=backend,
            trust_remote_code=True,
            disable_log_stats=True,
        )

    # ---- S4 native reference (run FIRST: only one engine can own the GPU)
    native_text = None
    try:
        t0 = time.perf_counter()
        llm_ref = build("FLASH_ATTN", "auto")
        outs = llm_ref.generate(prompts, sampling)
        native_text = outs[0].outputs[0].text
        record(
            "S4.native_reference",
            "PASS",
            seconds=round(time.perf_counter() - t0, 3),
            text=native_text,
        )
    except BaseException as e:  # noqa: BLE001
        record("S4.native_reference", "ERROR", error=e, traceback=trim_tb(e))
    finally:
        try:
            del llm_ref  # noqa: F821  (defined above when construction succeeded)
        except NameError:
            pass
        import gc

        gc.collect()
        import torch

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        time.sleep(2)

    # ---- S2 construct PSP_KV engine -------------------------------------
    llm_psp = None
    try:
        t0 = time.perf_counter()
        llm_psp = build("PSP_KV", "auto")
        record("S2.init_pspkv", "PASS", seconds=round(time.perf_counter() - t0, 2))
    except BaseException as e:  # noqa: BLE001
        record("S2.init_pspkv", "ERROR", error=e, traceback=trim_tb(e))

    # ---- S3 first request ----------------------------------------------
    psp_text = None
    if llm_psp is not None:
        try:
            t0 = time.perf_counter()
            outs = llm_psp.generate(prompts, sampling)
            psp_text = outs[0].outputs[0].text
            record(
                "S3.first_request",
                "PASS",
                seconds=round(time.perf_counter() - t0, 3),
                text=psp_text,
            )
        except BaseException as e:  # noqa: BLE001
            record("S3.first_request", "ERROR", error=e, traceback=trim_tb(e))

    # ---- S5 second request on PSP_KV -----------------------------------
    if llm_psp is not None:
        try:
            outs2 = llm_psp.generate(prompts, sampling)
            record("S5.second_request", "PASS", text=outs2[0].outputs[0].text,
                   same_as_first=(outs2[0].outputs[0].text == psp_text))
        except BaseException as e:  # noqa: BLE001
            record("S5.second_request", "ERROR", error=e, traceback=trim_tb(e))

    out["records"] = RECORDS
    out["pspkv_text"] = psp_text
    out["native_text"] = native_text
    out["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"report -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
