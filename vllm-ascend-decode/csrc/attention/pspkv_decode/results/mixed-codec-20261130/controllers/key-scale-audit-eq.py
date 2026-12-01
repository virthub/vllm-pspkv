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
destination = Path('/results/key-scale-audit.json')


def errors(source, channel):
    scale = source.abs().amax(dim=2 if channel else 3, keepdim=True).mul(1.0 / 127.0).clamp_min(1e-8)
    normalized = source * scale.reciprocal()
    reconstructed = normalized.round().clamp(-127, 127) * scale
    energy = source.square().sum(dim=(2, 3))
    return ((reconstructed - source).square().sum(dim=(2, 3)) / (energy + 1e-20)).cpu()


def alternative_error(source, kind):
    if kind == 'outlier4':
        index = source.abs().amax(dim=2).topk(4, dim=-1).indices
        mask = torch.zeros_like(source, dtype=torch.bool)
        mask.scatter_(3, index[:, :, None, :].expand(-1, -1, 128, -1), True)
        regular = source.masked_fill(mask, 0)
        scale = regular.abs().amax(dim=3, keepdim=True).mul(1.0/127.0).clamp_min(1e-8)
        reconstructed = (regular * scale.reciprocal()).round().clamp(-127,127)*scale
        reconstructed = torch.where(mask, source, reconstructed)
    else:
        calibration = source[:16]
        equalizer = calibration.square().mean(dim=(0,2)).sqrt() if 'rms' in kind else calibration.abs().amax(dim=(0,2))
        if kind.startswith('pair_'):
            pair = torch.maximum(equalizer[:,:64], equalizer[:,64:])
            equalizer = torch.cat((pair,pair),dim=-1)
        equalizer = equalizer.clamp_min(1e-5)[None,:,None,:]
        normalized = source/equalizer
        scale = normalized.abs().amax(dim=3,keepdim=True).mul(1.0/127.0).clamp_min(1e-8)
        reconstructed = (normalized*scale.reciprocal()).round().clamp(-127,127)*scale*equalizer
    return ((reconstructed-source).square().sum(dim=(2,3))/(source.square().sum(dim=(2,3))+1e-20)).cpu()


def install_and_wrap(args):
    original_install(args)
    module = importlib.import_module('vllm_ascend.attention.pspkv_mixed')
    original_writer = module.mixed_write_prefill

    def writer(key, value, slots, ranges, cache, status, policy):
        if id(cache) not in seen and key.shape[0] >= 4096 and key.shape[0] % 128 == 0:
            seen.add(id(cache))
            pages, heads = key.shape[0] // 128, key.shape[1]
            k = key.float().reshape(pages, 128, heads, 128).permute(0, 2, 1, 3).contiguous()
            v = value.float().reshape(pages, 128, heads, 128).permute(0, 2, 1, 3).contiguous()
            channel_k, token_k, channel_v = errors(k, True), errors(k, False), errors(v, True)
            threshold = policy.max_nmse
            old_accept = (channel_k <= threshold) & (channel_v <= threshold)
            new_accept = (token_k <= threshold) & (channel_v <= threshold)
            joined = []
            for start in range(4):
                count = (pages - start) // 4 * 4
                if count:
                    joined.append(float(new_accept[start:start+count].reshape(-1, 4, heads).all(dim=1).float().mean()))
            record = dict(layer_index=len(records), pages=pages, kv_heads=heads, threshold=threshold,
                          channel_k_mean=float(channel_k.mean()), token_k_mean=float(token_k.mean()),
                          channel_v_mean=float(channel_v.mean()),
                          channel_k_quantiles=channel_k.flatten().quantile(torch.tensor([0., .5, .9, .99, 1.])).tolist(),
                          token_k_quantiles=token_k.flatten().quantile(torch.tensor([0., .5, .9, .99, 1.])).tolist(),
                          old_page_head_accept_fraction=float(old_accept.float().mean()),
                          token_key_page_head_accept_fraction=float(new_accept.float().mean()),
                          token_key_four_page_join_fractions=joined,
                          channel_k_nmse=channel_k.tolist(), token_k_nmse=token_k.tolist(), channel_v_nmse=channel_v.tolist())
            alternatives = {}
            for kind in ('rms','pair_rms','max','pair_max','outlier4'):
                error = alternative_error(k,kind)
                accept = (error <= threshold) & (channel_v <= threshold)
                alternatives[kind] = dict(key_nmse_mean=float(error.mean()), accept_fraction=float(accept.float().mean()),
                                          key_nmse_quantiles=error.flatten().quantile(torch.tensor([0.,.5,.9,.99,1.])).tolist(),
                                          four_page_join_fraction=float(accept.reshape(-1,4,heads).all(dim=1).float().mean()))
            record['alternatives'] = alternatives
            records.append(record)
            destination.write_text(json.dumps(dict(complete=False, untimed_feasibility_only=True, layers=records), indent=2)+'\n')
            print('KEY_SCALE_AUDIT', {k:v for k,v in record.items() if not k.endswith('_nmse')}, flush=True)
            del k, v
        return original_writer(key, value, slots, ranges, cache, status, policy)

    module.mixed_write_prefill = writer


benchmark.install = install_and_wrap
benchmark.main()
assert len(records) == 28, len(records)
destination.write_text(json.dumps(dict(complete=True, untimed_feasibility_only=True,
                                      note='Torch FP32 simulation on actual model K/V; requires a new writer/reader before adoption',
                                      layers=records), indent=2)+'\n')
