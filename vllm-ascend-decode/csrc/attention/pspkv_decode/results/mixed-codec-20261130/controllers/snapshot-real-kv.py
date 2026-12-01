"""Untimed model-data feasibility audit; never use its request times for speedup."""

import importlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, '/plugin/benchmarks')
benchmark = importlib.import_module('bench_pspkv_mixed_cube_vllm')
original_install = benchmark.install
records = []
seen = set()
destination = Path('/results/snapshot-real-kv.json')


def errors(source, channel):
    scale = source.abs().amax(dim=2 if channel else 3, keepdim=True).mul(1.0 / 127.0).clamp_min(1e-8)
    normalized = source * scale.reciprocal()
    reconstructed = normalized.round().clamp(-127, 127) * scale
    energy = source.square().sum(dim=(2, 3))
    return ((reconstructed - source).square().sum(dim=(2, 3)) / (energy + 1e-20)).cpu()


def install_and_wrap(args):
    original_install(args)
    module = importlib.import_module('vllm_ascend.attention.pspkv_mixed')
    original_writer = module.mixed_write_prefill

    def writer(key, value, slots, ranges, cache, status, policy):
        if id(cache) not in seen and key.shape[0] >= 4096 and key.shape[0] % 128 == 0:
            seen.add(id(cache))
            ordinal=len(records)
            records.append(dict(layer_index=ordinal,tokens=key.shape[0]))
            if ordinal in (0,27):
                target=Path('/assets/real-model-kv');target.mkdir(exist_ok=True)
                torch.save(dict(layer_index=ordinal,key=key.cpu().contiguous(),value=value.cpu().contiguous()),target/f'layer-{ordinal}.pt')
                print('MODEL_KV_SAVED',ordinal,tuple(key.shape),flush=True)
        return original_writer(key, value, slots, ranges, cache, status, policy)

    module.mixed_write_prefill = writer


benchmark.install = install_and_wrap
benchmark.main()
assert len(records) == 28, len(records)
destination.write_text(json.dumps(dict(complete=True, untimed_feasibility_only=True,
                                      note='Torch FP32 simulation on actual model K/V; requires a new writer/reader before adoption',
                                      layers=records), indent=2)+'\n')
