# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FP32 online softmax for context shards, including fully masked tiles."""

import torch


def zigzag_positions(length, world, rank):
    if length % (2 * world):
        raise ValueError("input length must be divisible by 2 * CP size")
    half = length // (2 * world)
    return list(range(rank * half, (rank + 1) * half)) + list(
        range(length - (rank + 1) * half, length - rank * half)
    )


def update_online(maximum, denominator, accumulator, scores, values):
    new_max = torch.maximum(maximum, scores.amax(-1, keepdim=True))
    safe_max = torch.where(torch.isfinite(new_max), new_max, 0.0)
    alpha = torch.where(torch.isfinite(maximum), torch.exp(maximum - safe_max), 0.0)
    probabilities = torch.exp(scores - safe_max)
    return (
        new_max,
        denominator * alpha + probabilities.sum(-1, keepdim=True),
        accumulator * alpha + torch.bmm(probabilities, values),
    )


def attend_shard(query, kv, query_positions, key_positions, state, scale, kv_tile):
    """Cast bounded KV tiles; no full-context FP32 dequantized cache."""
    batch, heads, count, dim = query.shape
    kv_heads = kv.shape[2]
    group = heads // kv_heads
    q = query.reshape(batch * kv_heads, group * count, dim)
    q_positions = query_positions.repeat(group)
    maximum, denominator, accumulator = state
    for start in range(0, kv.shape[3], kv_tile):
        end = min(start + kv_tile, kv.shape[3])
        k = kv[0, :, :, start:end].float().reshape(batch * kv_heads, end - start, dim)
        v = kv[1, :, :, start:end].float().reshape(batch * kv_heads, end - start, dim)
        scores = torch.bmm(q, k.transpose(1, 2)) * scale
        scores.masked_fill_(
            key_positions[None, start:end] > q_positions[:, None], -torch.inf
        )
        maximum, denominator, accumulator = update_online(
            maximum, denominator, accumulator, scores, v
        )
    return maximum, denominator, accumulator


def causal_key_count(length, world, owner, max_query):
    half = length // (2 * world)
    return min(half, max(0, max_query - owner * half + 1)) + min(
        half, max(0, max_query - (length - (owner + 1) * half) + 1)
    )


def local_decode_length(prompt_length, world, rank, decode_inputs):
    if world < 1 or not 0 <= rank < world or decode_inputs < 0 or prompt_length % world:
        raise ValueError("invalid context partition or decode count")
    return prompt_length // world + (decode_inputs + world - 1 - rank) // world
