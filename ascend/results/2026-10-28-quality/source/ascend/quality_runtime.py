# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Explicitly enabled, single-request teacher forcing for quality experiments.

Measure the ORIGINAL model distribution before forcing the next reference
token. Prompt logprobs alone do not exercise compressed decode caches: our
prefill attention consumes the original BF16 projections.

This performs host synchronization and file IO and must never be enabled in
performance measurements. The client removes plan.json before timing.
"""

import json
import os
from pathlib import Path

import torch


def install():
    from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

    directory = Path(os.environ["PSPKV_QUALITY_CONTROL_DIR"])
    original = Qwen2ForCausalLM.compute_logits
    if getattr(original, "_pspkv_teacher_forcing", False):
        return
    current, position = None, 0

    def compute_logits(self, hidden_states):
        nonlocal current, position
        logits = original(self, hidden_states)
        if (directory / "disable").exists():
            Qwen2ForCausalLM.compute_logits = original
            return logits
        plan_file = directory / "plan.json"
        if logits is None or not plan_file.exists():
            return logits
        plan = json.loads(plan_file.read_text())
        if current is None or current["id"] != plan["id"]:
            current, position = plan, 0
        if position > 0 and os.environ.get("PSPKV_CACHE_QUALITY_AUDIT") == "1":
            from cache_quality_audit import audit_decode

            audit_decode()
        if logits.shape[0] != 1 or position >= len(current["tokens"]):
            raise RuntimeError("Quality plan requires exactly one active sequence")
        target = current["tokens"][position]
        distribution = logits[0].float()
        nll = (torch.logsumexp(distribution, dim=-1) - distribution[target]).item()
        top = distribution.argmax().item()
        row = {
            "id": current["id"],
            "position": position,
            "target": target,
            "top1": top,
            "nll": nll,
        }
        with (directory / "scores.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        logits.fill_(float("-inf"))
        logits[0, target] = 0
        position += 1
        return logits

    compute_logits._pspkv_teacher_forcing = True
    Qwen2ForCausalLM.compute_logits = compute_logits
