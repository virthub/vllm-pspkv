# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only validity checks for the pinned, single-device decode benchmark."""

import math
from collections import Counter

SCHEMA_VERSION = 2
REFERENCE_KV_NMSE = 5e-5
REFERENCE_COMPUTE_NMSE = 1e-4
PAGE_SIZE = 128
CONTEXT_MARGIN = 8
INSTRUMENTED_CUBE_OPTIMIZATIONS = frozenset(
    (
        "dual_trace",
        "deep_trace",
        "vscale_trace",
        "vscale_warm_trace",
        "group4_wait_trace",
        "group4_wait_fenced",
        "group4_p_proven_trace",
        "group4_score2_trace",
        "group4_score2_p_proven_trace",
        "group4_p_pipeline_trace",
        "group4_p_pipeline_proven_trace",
        "group4_p_pipeline_l1_batch_trace",
        "group4_q_publish_row_bounds_trace",
        "group4_q_publish_row_bounds_q_batch_trace",
        "group4_q_double_buffer_trace",
        "group4_kv_lookahead_trace",
        "group4_p_direct_publish_trace",
    )
)


def default_kv_bytes(batch, input_tokens):
    """Retain the reference experiment's pools, without assuming compression."""
    gib = 32 if batch > 1 and input_tokens >= 32768 else 8 if input_tokens >= 32768 else 4
    return gib * 1024**3


def cache_capacity(num_blocks, batch, input_tokens, output_tokens):
    required = batch * math.ceil((input_tokens + output_tokens + CONTEXT_MARGIN) / PAGE_SIZE)
    known = isinstance(num_blocks, int) and not isinstance(num_blocks, bool) and num_blocks > 0
    return dict(
        available_blocks=num_blocks if known else None,
        required_blocks=required,
        page_size=PAGE_SIZE,
        sufficient=known and num_blocks >= required,
        allocation="FP16 reserved spans; no online compressed allocator",
    )


class ScheduleTrace:
    """Observe existing scheduler outputs; never change admission or scheduling.

    This benchmark-only observer requires the pinned in-process engine. The
    same small Python bookkeeping runs for every native/custom control.
    """

    def __init__(self, scheduler):
        self.steps = []
        self.schedule = scheduler.schedule
        scheduler.schedule = self.observe

    def observe(self, *args, **kwargs):
        output = self.schedule(*args, **kwargs)
        tokens = list(output.num_scheduled_tokens.values())
        self.steps.append(
            dict(
                requests=len(tokens),
                decode=bool(tokens) and all(count == 1 for count in tokens),
                preemptions=len(output.preempted_req_ids or ()),
            )
        )
        return output

    def reset(self):
        self.steps.clear()


def concurrency_evidence(batch, output_tokens, first_token_counts, tokens_after_prefill, steps):
    expected = batch * (output_tokens - 1)
    histogram = Counter(step["requests"] for step in steps if step["decode"])
    preemptions = sum(step["preemptions"] for step in steps)
    first_batch_equal = len(first_token_counts) == batch and all(count == 1 for count in first_token_counts)
    decode_full_batch = bool(histogram) and set(histogram) == {batch}
    verified = (
        first_batch_equal
        and tokens_after_prefill == expected
        and (decode_full_batch or output_tokens == 1)
        and preemptions == 0
    )
    return dict(
        verified=verified,
        expected_suffix_tokens=expected,
        observed_suffix_tokens=tokens_after_prefill,
        first_token_counts=list(first_token_counts),
        decode_batch_histogram=dict(sorted(histogram.items())),
        preemptions=preemptions,
    )


def quantization_evidence(engine, audits):
    counts = {
        name: sum(layer.get(name, 0) for worker in audits for layer in worker)
        for name in ("fp16_page_heads", "int8_page_heads", "int8_qk_tiles", "int8_pv_tiles")
    }
    total = counts["fp16_page_heads"] + counts["int8_page_heads"]
    if engine == "native":
        status = "native_fp16"
    elif engine == "cube_fp16":
        status = "fp16_control"
    elif counts["int8_page_heads"] == 0:
        status = "all_fp16_fallback"
    elif engine == "vector":
        status = "int8_storage_vector_compute"
    elif counts["int8_qk_tiles"] == 0:
        status = "int8_storage_fp16_compute"
    elif engine.endswith("pv") and counts["int8_pv_tiles"] == 0:
        status = "int8_qk_only_pv_fallback"
    else:
        status = "int8_compute_active"
    return dict(
        status=status,
        **counts,
        int8_page_fraction=counts["int8_page_heads"] / total if total else None,
        scope="last-active-decode-batch; not request-wide path counts",
        errors_fully_guarded=True,
    )


def comparison_validity(record):
    """Recompute eligibility from raw evidence instead of trusting a label."""
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Missing current benchmark validity schema; retain legacy results separately")
    for name in ("kv_nmse", "q_nmse", "p_nmse"):
        value = record[name]
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid {name}")
    capacity = record["cache_capacity"]
    expected_capacity = cache_capacity(
        capacity["available_blocks"], record["batch"], record["input_tokens"], record["output_tokens"]
    )
    issues = []
    if record.get("cube_optimization") in INSTRUMENTED_CUBE_OPTIMIZATIONS:
        issues.append("instrumented_pipeline")
    if not expected_capacity["sufficient"]:
        issues.append("insufficient_or_unknown_cache_capacity")
    if not record["records"]:
        raise ValueError("No measured request rounds")
    rounds = []
    for row in record["records"]:
        evidence = concurrency_evidence(
            record["batch"],
            record["output_tokens"],
            row["first_token_counts"],
            row["tokens_after_prefill"],
            row["scheduler_steps"],
        )
        rounds.append(evidence)
    if not all(row["verified"] for row in rounds):
        issues.append("target_concurrency_not_verified")
    quant = quantization_evidence(record["engine"], record.get("cache_audit", []))
    if record["engine"] not in ("native", "cube_fp16") and quant["status"] != "int8_compute_active":
        issues.append(quant["status"])
    return dict(
        eligible_for_speedup=not issues,
        issues=issues,
        concurrency=rounds,
        quantization=quant,
    )
