# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""FP16-model INT8 KV reference and native-INT8-Cube execution paths.

No floating-point historical KV expansion is created during decode. Cube mode
uses two vendor quantized matmuls, with floating score/probability workspaces;
it is an unfused reference, not an all-on-chip attention kernel.
"""

import time

import torch
import torch_npu
from transformers.cache_utils import CacheLayerMixin

ACTIVE = None


def profile_start(rt):
    limit = getattr(rt, "profile_steps", 0)
    if limit <= 0 or rt.phase != "decode" or getattr(rt, "decode_step", 0) > limit:
        return None
    begin, end = (
        torch.npu.Event(enable_timing=True),
        torch.npu.Event(enable_timing=True),
    )
    begin.record()
    return begin, end, time.perf_counter()


def profile_end(rt, ticket, label):
    if ticket is None:
        return
    begin, end, host = ticket
    end.record()
    rt.profile_events.append((label, begin, end, (time.perf_counter() - host) * 1000))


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
        ticket = profile_start(self.rt)
        result = self._update(keys, values)
        profile_end(self.rt, ticket, "kv_write")
        return result

    def _update(self, keys, values, defer=True):
        if not self.is_initialized:
            self.lazy_initialization(keys, values)
        if getattr(self.rt, "graph_decode", False):
            dummy = self.rt.graph_dummy
            torch.ops.pspkv_int8_graph.write(
                keys.contiguous(),
                values.contiguous(),
                self.keys,
                self.values,
                self.center if self.center is not None else dummy,
                self.ks if self.ks is not None else dummy,
                self.vs if self.vs is not None else dummy,
                self.rt.graph_position,
            )
            return self.keys, self.values
        end = self.used + keys.shape[2]
        if end > self.rt.capacity:
            raise ValueError("KV capacity exceeded")
        if self.rt.phase == "prefill":
            self.raw_k, self.raw_v = keys, values
            if defer and getattr(self.rt, "overlap_prefill", False):
                if self.used:
                    raise ValueError("Overlapped prefill requires a fresh cache")
                if not hasattr(self.rt, "quant_stream"):
                    self.rt.quant_stream = torch.npu.Stream()
                self.pending_quant = True
                self.used = end
                return self.keys, self.values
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
            if getattr(self.rt, "fused_prefill", False) and self.used == 0:
                torch.ops.pspkv_int8_prefill.write(
                    keys.contiguous(),
                    values.contiguous(),
                    self.keys,
                    self.values,
                    self.center,
                    self.ks,
                    self.vs,
                )
            else:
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


def prepare_workspace(rt, b, hq, hk, device):
    if hasattr(rt, "q8"):
        return
    group = hq // hk
    rt.q8 = torch.empty(b * hk, group, 128, device=device, dtype=torch.int8)
    rt.qscale = torch.empty(b * hq, 8, device=device, dtype=torch.float32)
    rt.p8 = torch.empty(b * hk, group, rt.capacity, device=device, dtype=torch.int8)
    rt.denominator = torch.empty_like(rt.qscale)
    rt.output = torch.empty(b, hq, 1, 128, device=device, dtype=torch.float16)


def attend_cube_opt(q, layer, scaling):
    rt = layer.rt
    b, hq, _, d = q.shape
    hk = layer.keys.shape[1]
    torch.ops.pspkv_int8_opt.prepare_q(q.contiguous(), layer.ks, rt.q8, rt.qscale, hk)
    scores = torch_npu.npu_quant_matmul(
        rt.q8,
        layer.keys.reshape(b * hk, rt.capacity, d).transpose(1, 2),
        rt.mm_scale,
        output_dtype=torch.float16,
    )
    torch.ops.pspkv_int8_opt.softmax_p(
        scores, rt.qscale, rt.p8, rt.denominator, layer.used, scaling
    )
    raw = torch_npu.npu_quant_matmul(
        rt.p8,
        layer.values.reshape(b * hk, rt.capacity, d),
        rt.mm_scale,
        output_dtype=torch.float16,
    )
    torch.ops.pspkv_int8_opt.restore_out(
        raw, layer.vs, rt.denominator, rt.output, hq, hk
    )
    return rt.output


def attend_dispatch(q, layer, scaling):
    rt = layer.rt
    torch.ops.pspkv_int8_dispatch.attend(
        q.contiguous(),
        layer.keys,
        layer.values,
        layer.ks,
        layer.vs,
        rt.mm_scale,
        rt.q8,
        rt.qscale,
        rt.p8,
        rt.denominator,
        rt.output,
        layer.used,
        scaling,
    )
    return rt.output


def attend_folded(q, layer, scaling, flatten=False):
    rt = layer.rt
    torch.ops.pspkv_int8_folded.attend(
        q.contiguous(),
        layer.keys,
        layer.values,
        layer.ks,
        layer.vs,
        rt.one,
        rt.q16,
        rt.output,
        layer.used,
        scaling,
        flatten,
    )
    return rt.output


def attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    rt = ACTIVE
    ticket = profile_start(rt)
    layer = rt.cache.layers[module.layer_idx]
    b, h, qlen, d = query.shape
    if qlen > 1:
        if rt.mode in ("int8_cube_opt", "int8_cube_dispatch"):
            prepare_workspace(rt, b, h, key.shape[1], query.device)
        elif rt.mode == "int8_folded" and not hasattr(rt, "q16"):
            rt.q16 = torch.empty(b, h, 1, d, dtype=torch.float16, device=query.device)
            rt.output = torch.empty_like(rt.q16)
            rt.one = torch.ones(1, dtype=torch.float16, device=query.device)
        # New prompt attention consumes original floating projected K/V;
        # conversion into stored cache is included in the measured prefill.
        pending = getattr(layer, "pending_quant", False)
        ready = None
        if pending:
            ready = torch.npu.Event()
            ready.record()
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
        if pending:
            stream = rt.quant_stream
            stream.wait_event(ready)
            # Sources were allocated on the model stream; keep their storage
            # alive until the asynchronous compression stream has consumed it.
            layer.raw_k.record_stream(stream)
            layer.raw_v.record_stream(stream)
            with torch.npu.stream(stream):
                layer.used = 0
                layer._update(layer.raw_k, layer.raw_v, defer=False)
            layer.pending_quant = False
        layer.raw_k = layer.raw_v = None
    elif rt.mode == "int8_cube":
        out = attend_cube(query, layer, scaling)
    elif rt.mode == "int8_cube_opt":
        out = attend_cube_opt(query, layer, scaling)
    elif rt.mode == "int8_cube_dispatch":
        out = attend_dispatch(query, layer, scaling)
    elif rt.mode == "int8_folded":
        out = attend_folded(query, layer, scaling)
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
            actual_seq_lengths_kv=(
                None if getattr(rt, "graph_decode", False) else [layer.used] * b
            ),
            atten_mask=(rt.graph_mask if getattr(rt, "graph_decode", False) else None),
            **options,
        )[0]
    profile_end(rt, ticket, "attention")
    return out.transpose(1, 2), None
