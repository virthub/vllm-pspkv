# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FP16-model INT8 KV reference and native-INT8-Cube execution paths.

No floating-point historical KV expansion is created during decode. Cube mode
uses two vendor quantized matmuls, with floating score/probability workspaces;
it is an unfused reference, not an all-on-chip attention kernel.
"""

import torch
import torch_npu
from transformers.cache_utils import CacheLayerMixin

ACTIVE = None


def quantize(x, scale):
    return (x.float() / scale).round().clamp(-127, 127).to(torch.int8)


class Int8Layer(CacheLayerMixin):
    is_sliding = False

    def __init__(self, runtime):
        super().__init__()
        self.rt = runtime
        self.used = 0
        self.raw_k = self.raw_v = None
        self.center = self.ks = self.vs = None
        self.ks_half = self.vs_half = None

    def lazy_initialization(self, keys, values):
        b, h, _, d = keys.shape
        dtype = torch.float16 if self.rt.mode == "baseline" else torch.int8
        self.keys = torch.empty(
            b, h, self.rt.capacity, d, dtype=dtype, device=keys.device
        )
        self.values = torch.empty_like(self.keys)
        self.is_initialized = True

    def update(self, keys, values, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(keys, values)
        end = self.used + keys.shape[2]
        if end > self.rt.capacity:
            raise ValueError("KV capacity exceeded")
        if self.rt.phase == "prefill":
            self.raw_k, self.raw_v = keys, values
        if getattr(self.rt, "native_writer", False) and keys.shape[2] == 1:
            if self.rt.mode == "baseline":
                torch.ops.pspkv_int8_kv.copy(
                    keys.contiguous(),
                    values.contiguous(),
                    self.keys,
                    self.values,
                    self.used,
                )
            else:
                torch.ops.pspkv_int8_kv.write(
                    keys.contiguous(),
                    values.contiguous(),
                    self.keys,
                    self.values,
                    self.center,
                    self.ks,
                    self.vs,
                    self.used,
                )
        elif self.rt.mode == "baseline":
            self.keys[:, :, self.used : end].copy_(keys)
            self.values[:, :, self.used : end].copy_(values)
        else:
            if self.center is None:
                # A shared time-independent center leaves softmax unchanged
                # before quantization. K/V have independent channel scales.
                self.center = keys.float().mean(dim=(0, 2), keepdim=True)
                self.ks = (
                    (
                        (keys.float() - self.center)
                        .abs()
                        .amax(dim=(0, 2), keepdim=True)
                        / 127
                    )
                    .clamp_min(1e-6)
                    .half()
                    .float()
                )
                self.vs = (
                    (values.float().abs().amax(dim=(0, 2), keepdim=True) / 127)
                    .clamp_min(1e-6)
                    .half()
                    .float()
                )
                self.ks_half, self.vs_half = self.ks.half(), self.vs.half()
            self.keys[:, :, self.used : end].copy_(
                quantize(keys.float() - self.center, self.ks)
            )
            self.values[:, :, self.used : end].copy_(quantize(values, self.vs))
        self.used = end
        return self.keys, self.values

    def get_seq_length(self):
        return self.used

    def get_max_cache_shape(self):
        return self.rt.capacity

    def get_mask_sizes(self, query_length):
        return self.used + query_length, 0


def attend_cube(q, layer, scaling):
    rt = layer.rt
    b, hq, _, d = q.shape
    hk = layer.keys.shape[1]
    group = hq // hk
    # Fold K's channel scale into Q. This avoids a separate MMA per D-group.
    qf = q.reshape(b, hk, group, d).float() * layer.ks
    qs = qf.abs().amax(-1, keepdim=True).clamp_min(1e-7) / 127
    q8 = quantize(qf, qs).reshape(b * hk, group, d)
    k8 = layer.keys.reshape(b * hk, rt.capacity, d).transpose(1, 2)
    # Fixed output scale prevents FP16 overflow of the raw INT32 dot products.
    scores = torch_npu.npu_quant_matmul(
        q8, k8, rt.mm_scale, output_dtype=torch.float16
    ).float()
    scores = scores * (qs.reshape(b * hk, group, 1) * (65536 * scaling))
    scores.masked_fill_(rt.positions[None, None, :] >= layer.used, -torch.inf)
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    denominator = weights.sum(-1, keepdim=True)
    p8 = (weights * 127).round().clamp_(0, 127).to(torch.int8)
    y = torch_npu.npu_quant_matmul(
        p8,
        layer.values.reshape(b * hk, rt.capacity, d),
        rt.mm_scale,
        output_dtype=torch.float16,
    ).float()
    y = y.reshape(b, hk, group, d) * (layer.vs * (65536 / 127))
    y = y / denominator.reshape(b, hk, group, 1)
    return y.half().reshape(b, hq, 1, d)


def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    rt = ACTIVE
    layer = rt.cache.layers[module.layer_idx]
    b, h, qlen, d = query.shape
    if qlen > 1:
        # New prompt attention consumes original floating projected K/V;
        # conversion into stored cache is included in the measured prefill.
        out = torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            layer.raw_k.contiguous(),
            layer.raw_v.contiguous(),
            atten_mask=rt.mask,
            num_heads=h,
            num_key_value_heads=key.shape[1],
            input_layout="BNSD",
            scale=scaling,
            next_tokens=0,
            actual_seq_lengths=[qlen] * b,
            actual_seq_lengths_kv=[qlen] * b,
        )[0]
        layer.raw_k = layer.raw_v = None
    elif rt.mode == "int8_cube":
        out = attend_cube(query, layer, scaling)
    else:
        options = {}
        if rt.mode == "int8_fused":
            options = dict(
                key_antiquant_scale=layer.ks_half, value_antiquant_scale=layer.vs_half
            )
        out = torch_npu.npu_fused_infer_attention_score(
            query.contiguous(),
            layer.keys,
            layer.values,
            num_heads=h,
            num_key_value_heads=layer.keys.shape[1],
            input_layout="BNSD",
            scale=scaling,
            actual_seq_lengths=[1] * b,
            actual_seq_lengths_kv=[layer.used] * b,
            **options,
        )[0]
    return out.transpose(1, 2), None
