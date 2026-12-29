// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
namespace {
template <typename Index>
__global__ __vector__ void DirectPrefill(GM_ADDR source_k, GM_ADDR source_v,
    GM_ADDR arena_k, GM_ADDR arena_v, GM_ADDR slots, GM_ADDR ranges, GM_ADDR formats,
    GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v, GM_ADDR errors, GM_ADDR status,
    uint32_t tokens, uint32_t events, uint32_t pages, uint32_t heads, uint64_t arena_bytes,
    uint32_t kt, uint32_t kh, uint32_t vt, uint32_t vh, uint32_t policy, float tolerance, bool packed_value) {
  GlobalTensor<half> kg, vg, ka, va;
  GlobalTensor<int8_t> k8, v8;
  GlobalTensor<Index> sg;
  GlobalTensor<int64_t> rg, og;
  GlobalTensor<int32_t> fg, st;
  GlobalTensor<float> sk, sv, eg;
  kg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(source_k));
  vg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(source_v));
  ka.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(arena_k));
  va.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(arena_v));
  k8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(arena_k));
  v8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(arena_v));
  sg.SetGlobalBuffer(reinterpret_cast<__gm__ Index*>(slots));
  rg.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(ranges));
  og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  st.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));
  sk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_k));
  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));
  eg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(errors));
  TPipe pipe;
  TBuf<TPosition::VECCALC> rb, fb, wb, pb, mb, sb, cb, vb;
  pipe.InitBuffer(rb, 2 * PAGE * DIM * 2);
  pipe.InitBuffer(fb, TILE * DIM * 4);
  pipe.InitBuffer(wb, TILE * DIM * 4);
  pipe.InitBuffer(pb, 2 * PAGE * DIM);
  pipe.InitBuffer(mb, 4 * DIM * 4);
  pipe.InitBuffer(sb, 256 * 4);
  pipe.InitBuffer(cb, 32);
  LocalTensor<uint32_t> value_offsets;
  if (packed_value) {
    pipe.InitBuffer(vb, VALUE_BLOCK_ELEMENTS * sizeof(uint32_t));
    value_offsets = vb.Get<uint32_t>();
  }
  bool value_offsets_ready = false;
  auto raw = rb.Get<half>();
  auto f = fb.Get<float>(), w = wb.Get<float>(), m = mb.Get<float>(), stats = sb.Get<float>();
  auto packed = pb.Get<int8_t>();
  auto code = cb.Get<int32_t>();
  // One core owns a complete source page and checks its mapping once, then
  // encodes its heads. No cross-core reset/scatter/seal ordering is needed.
  for (uint32_t job = GetBlockIdx(); job < events; job += GetBlockNum()) {
    const int64_t first = rg.GetValue(job * 2), requested = rg.GetValue(job * 2 + 1);
    uint32_t mapping_error = first < 0 || requested < 1 || requested > PAGE ||
        uint64_t(first) >= tokens || uint64_t(requested) > tokens - uint64_t(first) ? 16 : 0;
    int64_t slot = -1;
    if (!mapping_error) {
      slot = sg.GetValue(first);
      if (slot < 0 || uint64_t(slot) >= uint64_t(pages) * PAGE || slot % PAGE) mapping_error = 1;
      else {
        for (uint32_t t = 0; t < uint32_t(requested); ++t)
          if (int64_t(sg.GetValue(first + t)) != slot + t) mapping_error |= 2;
      }
    }
    for (uint32_t head = 0; head < heads; ++head) {
      uint32_t error = mapping_error;
      int64_t offset = 0;
      uint32_t mh = 0;
      if (!error) {
        mh = uint32_t(slot) / PAGE * heads + head;
        offset = og.GetValue(mh);
        if (offset < 0 || uint64_t(offset) % 32 || SPAN > arena_bytes || uint64_t(offset) > arena_bytes - SPAN)
          error |= 8;
      }
      Duplicate(code, int32_t(0), 8);
      code.SetValue(0, int32_t(error));
      pipe_barrier(PIPE_ALL);
      DataCopy(st[(uint64_t(job) * heads + head) * 8], code, 8);
      pipe_barrier(PIPE_ALL);
      if (error) continue;
      const uint32_t count = static_cast<uint32_t>(requested);
      DataCopyParams kp(count, DIM * 2 / 32, (kt - DIM) * 2 / 32, 0);
      DataCopyParams vp(count, DIM * 2 / 32, (vt - DIM) * 2 / 32, 0);
      DataCopy(raw, kg[uint64_t(first) * kt + head * kh], kp);
      DataCopy(raw[PAGE * DIM], vg[uint64_t(first) * vt + head * vh], vp);
      pipe_barrier(PIPE_ALL);
      bool quant = false;
      Duplicate(stats, 0.0f, 256);
      if (count == PAGE && policy != 0)
        quant = EvaluateMixedPage(raw, f, w, packed, m, stats, policy, tolerance, packed_value);
      if (quant) {
        pipe_barrier(PIPE_ALL);
        DataCopy(k8[offset], packed, PAGE * DIM);
        StoreInt8ValuePage(v8[offset], packed[PAGE * DIM], raw[PAGE * DIM], f, value_offsets,
                          w.ReinterpretCast<uint32_t>(), packed_value, value_offsets_ready);
        DataCopy(sk[uint64_t(mh) * DIM], m, DIM);
        DataCopy(sv[uint64_t(mh) * DIM], m[DIM], DIM);
      } else {
        // Evaluation reuses raw as a cast temporary. Reload the lossless
        // originals on fallback; do not publish those temporary integer halves.
        if (count == PAGE && policy != 0) {
          DataCopy(raw, kg[uint64_t(first) * kt + head * kh], kp);
          DataCopy(raw[PAGE * DIM], vg[uint64_t(first) * vt + head * vh], vp);
          pipe_barrier(PIPE_ALL);
        }
        DataCopy(ka[offset / 2], raw, count * DIM);
        DataCopy(va[offset / 2], raw[PAGE * DIM], count * DIM);
      }
      pipe_barrier(PIPE_ALL);
      if (count == PAGE) DataCopy(eg[uint64_t(mh) * 8], stats, 8);
      Duplicate(code, int32_t(0), 8);
      code.SetValue(0, int32_t(quant));
      pipe_barrier(PIPE_ALL);
      // Payload and scales complete before a reused physical page is published.
      DataCopy(fg[uint64_t(mh) * 8], code, 8);
      pipe_barrier(PIPE_ALL);
    }
  }
}
}  // namespace

void mixed_write_prefill(const at::Tensor& key, const at::Tensor& value, at::Tensor& k, at::Tensor& v,
    const at::Tensor& slots, const at::Tensor& ranges, at::Tensor& formats, const at::Tensor& offsets,
    at::Tensor& sk, at::Tensor& sv, at::Tensor& errors, at::Tensor& status, int64_t policy, double tolerance,
    bool packed_value) {
#ifdef PSPKV_MIXED_ND_ONLY
  TORCH_CHECK(!packed_value, "Vector decode requires ND values");
#endif
  mixed_metadata(k, v, formats, offsets, sk, sv);
  TORCH_CHECK(key.dim() == 3 && key.size(0) > 0 && key.size(1) == formats.size(1) && key.size(2) == DIM &&
      value.sizes() == key.sizes() && key.scalar_type() == at::kHalf && value.scalar_type() == at::kHalf &&
      key.stride(2) == 1 && value.stride(2) == 1, "FP16 source [tokens,kv_heads,128] required");
  TORCH_CHECK(key.stride(0) >= DIM && value.stride(0) >= DIM && key.stride(0) % 16 == 0 &&
      value.stride(0) % 16 == 0 && key.stride(1) % 16 == 0 && value.stride(1) % 16 == 0,
      "32-byte aligned input channel rows required");
  TORCH_CHECK((slots.scalar_type() == at::kInt || slots.scalar_type() == at::kLong) &&
      slots.numel() == key.size(0), "One int32/int64 slot per source token required");
  TORCH_CHECK(ranges.scalar_type() == at::kLong && ranges.dim() == 2 && ranges.size(0) > 0 && ranges.size(1) == 2,
      "int64 fresh page descriptors [pages,2] required");
  TORCH_CHECK(status.scalar_type() == at::kInt && status.numel() == ranges.size(0) * formats.size(1) * 8 &&
      errors.scalar_type() == at::kFloat && errors.sizes() == formats.sizes() && policy >= 0 && policy <= 2 &&
      std::isfinite(tolerance) && tolerance >= 0 && tolerance <= 1, "Invalid status/errors/policy/tolerance");
  for (const auto* t : std::initializer_list<const at::Tensor*>{&key, &value, &slots, &ranges, &status, &errors})
    TORCH_CHECK(t->device() == k.device(), "All prefill inputs must share the cache device");
  for (const auto* t : std::initializer_list<const at::Tensor*>{&slots, &ranges, &status, &errors})
    TORCH_CHECK(t->is_contiguous(), "Contiguous mapping, descriptors and diagnostics required");
  const c10::DeviceGuard guard(k.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(true);
#define PREFILL_ARGS (GM_ADDR)key.const_data_ptr(), (GM_ADDR)value.const_data_ptr(), \
    (GM_ADDR)k.mutable_data_ptr(), (GM_ADDR)v.mutable_data_ptr(), (GM_ADDR)slots.const_data_ptr(), \
    (GM_ADDR)ranges.const_data_ptr(), (GM_ADDR)formats.mutable_data_ptr(), (GM_ADDR)offsets.const_data_ptr(), \
    (GM_ADDR)sk.mutable_data_ptr(), (GM_ADDR)sv.mutable_data_ptr(), (GM_ADDR)errors.mutable_data_ptr(), \
    (GM_ADDR)status.mutable_data_ptr(), key.size(0), ranges.size(0), formats.size(0), formats.size(1), \
    k.numel(), key.stride(0), key.stride(1), value.stride(0), value.stride(1), policy, float(tolerance), packed_value
  const uint32_t cores = std::min<int64_t>(40, ranges.size(0));
  if (slots.scalar_type() == at::kInt) DirectPrefill<int32_t><<<cores, nullptr, stream>>>(PREFILL_ARGS);
  else DirectPrefill<int64_t><<<cores, nullptr, stream>>>(PREFILL_ARGS);
#undef PREFILL_ARGS
}

TORCH_LIBRARY_FRAGMENT(pspkv_ascend_mixed, m) {
  m.def("write_prefill(Tensor key, Tensor value, Tensor(a!) k, Tensor(b!) v, Tensor slots, Tensor ranges, "
        "Tensor(c!) formats, Tensor offsets, Tensor(d!) sk, Tensor(e!) sv, Tensor(f!) errors, Tensor(g!) status, "
        "int policy, float tolerance, bool packed_value=False) -> ()");
}
TORCH_LIBRARY_IMPL(pspkv_ascend_mixed, PrivateUse1, m) {
  m.impl("write_prefill", TORCH_FN(mixed_write_prefill));
}
