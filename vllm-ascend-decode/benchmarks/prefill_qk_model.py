# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in benchmark adapter for fused Qwen3 FP16 prefill Q/K preparation."""

import argparse
import hashlib
import importlib
import json
import sys
from collections import Counter
from pathlib import Path

import bench_pspkv_mixed_cube_vllm as benchmark
import torch
from prefill_qk import qk_norm_rope
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

from vllm.model_executor.models.qwen3 import Qwen3Attention
from vllm.utils.torch_utils import direct_register_custom_op


def install_fusion():
    original = Qwen3Attention.forward
    runner = importlib.import_module("vllm_ascend.worker.model_runner_v1").NPUModelRunner
    original_load = runner.load_model
    launches = Counter()

    def prepare(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        q_size: int,
        kv_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        init_device_properties_triton()
        launches[int(qkv.shape[0])] += 1
        return qk_norm_rope(qkv, positions, cos_sin, q_weight, k_weight, eps, q_size, kv_size, tile=4)

    def prepare_fake(
        qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        eps: float,
        q_size: int,
        kv_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return qkv.new_empty((qkv.shape[0], q_size)), qkv.new_empty((qkv.shape[0], kv_size))

    direct_register_custom_op("pspkv_prefill_qk", prepare, mutates_args=[], fake_impl=prepare_fake)

    def forward(self, positions, hidden_states):
        rope = self.rotary_emb
        if (
            hidden_states.shape[0] < 128
            or hidden_states.dtype != torch.float16
            or (self.q_size, self.kv_size, self.head_dim) != (2048, 1024, 128)
            or positions.dim() != 1
            or not rope.is_neox_style
            or rope.rotary_dim != self.head_dim
            or getattr(self.q_norm, "bias_loaded", False)
            or getattr(self.k_norm, "bias_loaded", False)
            or self.q_norm.variance_epsilon != self.k_norm.variance_epsilon
        ):
            return original(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k = torch.ops.vllm.pspkv_prefill_qk(
            qkv.contiguous(),
            positions.contiguous(),
            rope.cos_sin_cache,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.variance_epsilon,
            self.q_size,
            self.kv_size,
        )
        v = qkv[..., self.q_size + self.kv_size :]
        out, _ = self.o_proj(self.attn(q, k, v))
        return out

    def load_model(self):
        # The platform installs its Qwen3 hook during LLM construction.
        # Bind our experiment after that patch and before the first compile.
        nonlocal original
        original = Qwen3Attention.forward
        Qwen3Attention.forward = forward
        print("PREFILL_QK_MODEL_HOOK", original.__module__, original.__name__, flush=True)
        return original_load(self)

    def restore():
        runner.load_model = original_load
        if Qwen3Attention.forward is forward:
            Qwen3Attention.forward = original

    runner.load_model = load_model
    return restore, launches


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--qk-prep", choices=("fused_tile4",), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    restore, launches = install_fusion()
    try:
        sys.argv = [sys.argv[0], *remaining, "--output", str(args.output)]
        paths = benchmark.main()
    finally:
        restore()
    for path in paths:
        record = json.loads(path.read_text())
        assert record["batch"] * record["input_tokens"] in launches, f"Missing fused model prefill: {launches}"
        record.update(prefill_qk=args.qk_prep, prefill_qk_launches=dict(launches))
        for entry in ("prefill_qk_model.py", "prefill_qk.py"):
            record["source_sha256"][f"benchmarks/{entry}"] = hashlib.sha256(
                Path(__file__).with_name(entry).read_bytes()
            ).hexdigest()
        path.write_text(json.dumps(record, indent=2) + "\n")
    print("PREFILL_QK_LAUNCHES", dict(launches), flush=True)


if __name__ == "__main__":
    main()
