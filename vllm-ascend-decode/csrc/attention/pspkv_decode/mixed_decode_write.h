// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
namespace {

template <typename Index>
__global__ __vector__ void AppendDecode(GM_ADDR key, GM_ADDR value, GM_ADDR arena_k, GM_ADDR arena_v, GM_ADDR slots,
    GM_ADDR formats, GM_ADDR offsets, GM_ADDR scales_k, GM_ADDR scales_v, GM_ADDR errors, GM_ADDR status,
    uint32_t tokens, uint32_t pages, uint32_t heads, uint64_t arena_bytes,
    uint32_t kt, uint32_t kh, uint32_t vt, uint32_t vh, uint32_t policy, float tolerance, bool packed_value) {
  GlobalTensor<half> kg, vg, ka, va;
  GlobalTensor<int8_t> k8, v8;
  GlobalTensor<Index> sg;
  GlobalTensor<int32_t> fg, st;
  GlobalTensor<int64_t> og;
  GlobalTensor<float> sk, sv, eg;
  kg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(key));
  vg.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(value));
  ka.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(arena_k));
  va.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(arena_v));
  k8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(arena_k));
  v8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(arena_v));
  sg.SetGlobalBuffer(reinterpret_cast<__gm__ Index*>(slots));
  fg.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(formats));
  og.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offsets));
  sk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_k));
  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));
  eg.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(errors));
  st.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));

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
  DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(fg);

  // Decode supplies one live token per sequence and exclusive writable pages.
  // This core owns every write to its page/head, including reuse and sealing.
  for (uint32_t job = GetBlockIdx(); job < tokens * heads; job += GetBlockNum()) {
    const uint32_t t = job / heads, head = job % heads;
    const int64_t slot = sg.GetValue(t);
    const bool in_range = slot >= 0 && uint64_t(slot) < uint64_t(pages) * PAGE;
    uint32_t error = 1;
    uint64_t mh = 0;
    uint32_t row = 0;
    int64_t offset = 0;
    if (in_range) {
      row = uint32_t(slot % PAGE);
      mh = uint64_t(slot / PAGE) * heads + head;
      error = row != 0 && fg.GetValue(mh * 8) != 0 ? 4 : 0;
      offset = og.GetValue(mh);
      if (offset < 0 || uint64_t(offset) % 32 || SPAN > arena_bytes || uint64_t(offset) > arena_bytes - SPAN)
        error |= 8;
    }
    Duplicate(code, int32_t(0), 8);
    pipe_barrier(PIPE_ALL);
    if (in_range && row == 0 && error) DataCopy(fg[mh * 8], code, 8);
    if (error) {
      pipe_barrier(PIPE_ALL);
      code.SetValue(0, int32_t(error));
    }
    pipe_barrier(PIPE_ALL);
    DataCopy(st[uint64_t(job) * 8], code, 8);
    if (error) {
      pipe_barrier(PIPE_ALL);
      continue;
    }

    const uint64_t src_k = uint64_t(t) * kt + head * kh, src_v = uint64_t(t) * vt + head * vh;
    const bool closing = row == PAGE - 1;
    const bool evaluate = closing && policy != 0;
    const uint32_t tail = evaluate ? (PAGE - 1) * DIM : 0;
    if (closing) Duplicate(stats, 0.0f, 256);
    if (evaluate) {
      DataCopy(raw, ka[offset / 2], tail);
      DataCopy(raw[PAGE * DIM], va[offset / 2], tail);
    }
    DataCopy(raw[tail], kg[src_k], DIM);
    DataCopy(raw[PAGE * DIM + tail], vg[src_v], DIM);
    pipe_barrier(PIPE_ALL);

    const bool quant = evaluate && EvaluateMixedPage(raw, f, w, packed, m, stats, policy, tolerance, packed_value);
    if (quant) {
      pipe_barrier(PIPE_ALL);
      DataCopy(k8[offset], packed, PAGE * DIM);
      StoreInt8ValuePage(v8[offset], packed[PAGE * DIM], raw[PAGE * DIM], f, value_offsets,
                        w.ReinterpretCast<uint32_t>(), packed_value, value_offsets_ready);
      DataCopy(sk[mh * DIM], m, DIM);
      DataCopy(sv[mh * DIM], m[DIM], DIM);
    } else {
      // Older rows are still lossless in GM. Evaluation can overwrite the UB
      // input, so reload the final row from the source on an FP16 fallback.
      if (evaluate) {
        DataCopy(raw[tail], kg[src_k], DIM);
        DataCopy(raw[PAGE * DIM + tail], vg[src_v], DIM);
        pipe_barrier(PIPE_ALL);
      }
      const uint64_t dst = uint64_t(offset) / 2 + row * DIM;
      DataCopy(ka[dst], raw[tail], DIM);
      DataCopy(va[dst], raw[PAGE * DIM + tail], DIM);
    }
    pipe_barrier(PIPE_ALL);
    if (closing) DataCopy(eg[mh * 8], stats, 8);
    if (row == 0 || closing) {
      code.SetValue(0, int32_t(quant));
      pipe_barrier(PIPE_ALL);
      DataCopy(fg[mh * 8], code, 8);
    }
    pipe_barrier(PIPE_ALL);
  }
}

void mixed_write_decode(const at::Tensor& key, const at::Tensor& value, at::Tensor& k, at::Tensor& v,
    const at::Tensor& slots, at::Tensor& formats, const at::Tensor& offsets, at::Tensor& sk, at::Tensor& sv,
    at::Tensor& errors, at::Tensor& status, int64_t policy, double tolerance, bool packed_value) {
#ifdef PSPKV_MIXED_ND_ONLY
  TORCH_CHECK(!packed_value, "Vector decode requires ND values");
#endif
  check_mixed_append(key, value, k, v, slots, formats, offsets, sk, sv, errors, status, policy, tolerance);
  const c10::DeviceGuard guard(k.device());
  auto stream = c10_npu::getCurrentNPUStream().stream(true);
  const uint32_t cores = std::min<int64_t>(40, key.size(0) * key.size(1));
#define DECODE_WRITE_ARGS (GM_ADDR)key.const_data_ptr(), (GM_ADDR)value.const_data_ptr(), \
    (GM_ADDR)k.mutable_data_ptr(), (GM_ADDR)v.mutable_data_ptr(), (GM_ADDR)slots.const_data_ptr(), \
    (GM_ADDR)formats.mutable_data_ptr(), (GM_ADDR)offsets.const_data_ptr(), (GM_ADDR)sk.mutable_data_ptr(), \
    (GM_ADDR)sv.mutable_data_ptr(), (GM_ADDR)errors.mutable_data_ptr(), (GM_ADDR)status.mutable_data_ptr(), \
    key.size(0), formats.size(0), formats.size(1), k.numel(), key.stride(0), key.stride(1), \
    value.stride(0), value.stride(1), policy, float(tolerance), packed_value
  if (slots.scalar_type() == at::kInt) AppendDecode<int32_t><<<cores, nullptr, stream>>>(DECODE_WRITE_ARGS);
  else AppendDecode<int64_t><<<cores, nullptr, stream>>>(DECODE_WRITE_ARGS);
#undef DECODE_WRITE_ARGS
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(pspkv_ascend_mixed, m) {
  m.def("write_decode(Tensor key, Tensor value, Tensor(a!) k, Tensor(b!) v, Tensor slots, Tensor(c!) formats, "
        "Tensor offsets, Tensor(d!) sk, Tensor(e!) sv, Tensor(f!) errors, Tensor(g!) status, int policy, "
        "float tolerance, bool packed_value=False) -> ()");
}
TORCH_LIBRARY_IMPL(pspkv_ascend_mixed, PrivateUse1, m) {
  m.impl("write_decode", TORCH_FN(mixed_write_decode));
}
