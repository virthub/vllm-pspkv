"""Isolated shared-Q reader prototype; the production writer is added only after timing it."""

import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE / 'equalized-source'
manifest = json.loads((BASE/'source-r2b-sha256.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest,name
files = {}


def edit(name,before,after,count=1):
    data=files.get(name,(ROOT/name).read_text())
    assert data.count(before)==count,(name,before[:90],data.count(before),count)
    files[name]=data.replace(before,after)


CSRC='csrc/attention/pspkv_decode/'
SHARED=1<<42
presets={'group4_sharedq':46898278303|SHARED,'group4_sharedq_chunk':3345433161631|SHARED}
asc=CSRC+'mixed_cube.asc'
edit(asc,'constexpr uint64_t OPT_QUAD_CHUNK_SM = uint64_t(1) << 40, OPT_QUAD_CHUNK_ACC = uint64_t(1) << 41;',
     'constexpr uint64_t OPT_QUAD_CHUNK_SM = uint64_t(1) << 40, OPT_QUAD_CHUNK_ACC = uint64_t(1) << 41;\n'
     'constexpr uint64_t OPT_SHARED_QUERY = uint64_t(1) << 42;')
edit(asc,'bool paired = false, int64_t optimizations = 0, const at::Tensor* routes = nullptr) {',
     'bool paired = false, int64_t optimizations = 0, const at::Tensor* routes = nullptr, const at::Tensor* equalizers = nullptr) {')
edit(asc,'  const uint32_t diagnostic_stride = optimizations ? 16 : 8;\n  TORCH_CHECK(scratch.scalar_type()',
     '  if ((optimizations & pspkv_mixed_cube::OPT_SHARED_QUERY) && (int8_qk || int8_pv)) {\n'
     '    TORCH_CHECK(int8_qk && int8_pv && paired && query_nmse >= 1e-5 && probability_nmse >= 1e-5 &&\n'
     '      q.size(1) / formats.size(1) <= 2, "Shared Q supports paired INT8 GQA <=2 and Q/P budgets >=1e-5");\n'
     '    TORCH_CHECK(equalizers && equalizers->sizes() == sk.sizes() && equalizers->scalar_type() == at::kFloat &&\n'
     '      equalizers->is_contiguous() && equalizers->device() == k.device(), "Missing/invalid shared-Q equalizer metadata");\n'
     '  }\n'
     '  const uint32_t diagnostic_stride = optimizations ? 16 : 8;\n  TORCH_CHECK(scratch.scalar_type()')
edit(asc,'optimizations == 3300335873951,',
     'optimizations == 3300335873951 || '+ ' || '.join(f'optimizations == {v}' for v in presets.values())+',')
edit(asc,'    case 3300335873951: launch(std::integral_constant<uint64_t, 3300335873951>{}); break;',
     '    case 3300335873951: launch(std::integral_constant<uint64_t, 3300335873951>{}); break;\n'
     +'\n'.join(f'    case {v}: launch(std::integral_constant<uint64_t, {v}>{{}}); break;' for v in presets.values()))
anchor='        routes ? (GM_ADDR)routes->mutable_data_ptr() : (GM_ADDR)scratch.mutable_data_ptr());'
# Only the first launch is Quad; the later Grouped fallbacks retain their ABI.
data=files[asc];position=data.index(anchor);data=data[:position]+data[position:].replace(anchor,
    '        routes ? (GM_ADDR)routes->mutable_data_ptr() : (GM_ADDR)scratch.mutable_data_ptr(),\n'
    '        equalizers ? (GM_ADDR)equalizers->const_data_ptr() : nullptr);',1);files[asc]=data
host='''void mixed_cube_sharedq_opt(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& formats, const at::Tensor& offsets, const at::Tensor& sk, const at::Tensor& sv,
    const at::Tensor& lengths, const at::Tensor& tables, at::Tensor& out, at::Tensor& partials,
    at::Tensor& lse, at::Tensor& status, at::Tensor& scratch, at::Tensor& diagnostics,
    at::Tensor& routes, const at::Tensor& equalizers, int64_t splits, double scale, bool int8_qk,
    double query_nmse, bool int8_pv, double probability_nmse, int64_t optimizations) {
  TORCH_CHECK(optimizations & pspkv_mixed_cube::OPT_SHARED_QUERY, "Shared-Q specialization required");
  mixed_cube_impl(q,k,v,formats,offsets,sk,sv,lengths,tables,out,partials,lse,status,scratch,diagnostics,
    splits,scale,int8_qk,query_nmse,int8_pv,probability_nmse,true,optimizations,&routes,&equalizers);
}

'''
edit(asc,'void mixed_cube_opt(const at::Tensor& q,',host+'void mixed_cube_opt(const at::Tensor& q,')
edit(asc,'  m.def("cube_opt(Tensor q,',
     '  m.def("cube_sharedq_opt(Tensor q, Tensor k, Tensor v, Tensor formats, Tensor offsets, Tensor sk, Tensor sv, "\n'
     '        "Tensor lengths, Tensor tables, Tensor(a!) out, Tensor(b!) partials, Tensor(c!) lse, Tensor(d!) status, "\n'
     '        "Tensor(e!) scratch, Tensor(f!) diagnostics, Tensor(g!) routes, Tensor equalizers, int splits, float scale, "\n'
     '        "bool int8_qk, float query_nmse, bool int8_pv, float probability_nmse, int optimizations) -> ()");\n'
     '  m.def("cube_opt(Tensor q,')
edit(asc,'  m.impl("cube_opt", TORCH_FN(mixed_cube_opt));',
     '  m.impl("cube_opt", TORCH_FN(mixed_cube_opt));\n  m.impl("cube_sharedq_opt", TORCH_FN(mixed_cube_sharedq_opt));')
worker=CSRC+'mixed_cube_worker.h'
edit(worker,'uint32_t blocks, uint64_t arena_bytes) {\n  CubePage page;',
     'uint32_t blocks, uint64_t arena_bytes, bool accept_equalized = false) {\n  CubePage page;')
edit(worker,'  const uint64_t span = uint64_t(MC_TILE) * DIM * (page.format == 1 ? 1 : 2);\n  page.valid = page.format <= 1 &&',
     '  const bool equalized = accept_equalized && page.format == 3;\n'
     '  const uint64_t span = uint64_t(MC_TILE) * DIM * (page.format == 1 || equalized ? 1 : 2);\n'
     '  page.valid = (page.format <= 1 || equalized) &&')
edit(worker,'  if (page.valid) page.offset = offset;',
     '  if (equalized) {\n'
     '    const int32_t owner = formats.GetValue(index * 8 + 1), first = tables.GetValue(uint64_t(seq) * max_pages);\n'
     '    page.valid &= owner == first && first >= 0 && uint32_t(first) < blocks;\n'
     '  }\n'
     '  if (page.valid) page.offset = offset;')
quadworker=CSRC+'mixed_cube_quad_worker.h'
edit(quadworker,'bool compact_bank = false, bool interleave_keys = false) {',
     'bool compact_bank = false, bool interleave_keys = false, bool accept_equalized = false) {')
edit(quadworker,'max_pages, kvheads, blocks, arena_bytes);\n    if (prefetched[p].valid)',
     'max_pages, kvheads, blocks, arena_bytes, accept_equalized);\n    if (prefetched[p].valid)')
for before,after in (
    ('compact_bank && prefetched[p].format != 1','compact_bank && prefetched[p].format != 1 && prefetched[p].format != 3'),
    ('clean_p && prefetched[p].format != 1','clean_p && prefetched[p].format != 1 && prefetched[p].format != 3'),
    ('if (prefetched[p].format == 1)','if (prefetched[p].format == 1 || prefetched[p].format == 3)'),
    ('if (page_prefetch[p].format == 1 && inferred_pv)','if ((page_prefetch[p].format == 1 || page_prefetch[p].format == 3) && inferred_pv)'),
): edit(quadworker,before,after)
edit(quadworker,'compact_banks, exchange_keys);','compact_banks, exchange_keys, (Optimizations & OPT_SHARED_QUERY) != 0);',count=2)
edit(quadworker,'nullptr, true, exchange_keys);','nullptr, true, exchange_keys, (Optimizations & OPT_SHARED_QUERY) != 0);',count=3)
quad=CSRC+'mixed_cube_quad.h'
edit(quad,'if (format == 1) {','if (format == 1 || format == 3) {')
edit(quad,'float probability_nmse, bool paired, GM_ADDR routes) {',
     'float probability_nmse, bool paired, GM_ADDR routes, GM_ADDR equalizers = nullptr) {')
edit(quad,'int8_qk, query_nmse, routes);','int8_qk, query_nmse, routes, equalizers);')
edit(quad,'gatherb, exchangeb;','gatherb, exchangeb, token_scaleb;')
edit(quad,'  auto raw = rawb.Get<int8_t>(), qbytes = qbb.Get<int8_t>();',
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) pipe.InitBuffer(token_scaleb, QUAD_PAGES * DIM * sizeof(float));\n'
     '  auto raw = rawb.Get<int8_t>(), qbytes = qbb.Get<int8_t>();')
edit(quad,'  GlobalTensor<float> sv, pg, gs, go, dg, relay_float;',
     '  LocalTensor<float> token_scales;\n'
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) token_scales = token_scaleb.Get<float>();\n'
     '  GlobalTensor<float> sv, sk_token, pg, gs, go, dg, relay_float;')
edit(quad,'  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));',
     '  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));\n'
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) sk_token.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_k));')
edit(quad,'prepared[p].format == 1','(prepared[p].format == 1 || prepared[p].format == 3)',count=3)
edit(quad,'page.format == 1','(page.format == 1 || page.format == 3)',count=2)
edit(quad,'          DataCopy(value_scales[p * DIM], sv[prepared[p].scale_index], DIM);',
     '          DataCopy(value_scales[p * DIM], sv[prepared[p].scale_index], DIM);\n'
     '        if constexpr (Optimizations & OPT_SHARED_QUERY)\n'
     '          if (!prepared[p].error && prepared[p].format == 3)\n'
     '            DataCopy(token_scales[p * DIM], sk_token[prepared[p].scale_index], DIM);')
anchor='      // Every active diagonal is overwritten.'
edit(quad,anchor,
     '      if constexpr (Optimizations & OPT_SHARED_QUERY) {\n'
     '        if (batch_restore_qk) {\n'
     '          for (uint32_t p = 0; p < count; ++p) if (prepared[p].format == 3)\n'
     '            for (uint32_t d = 0; d < DIM; d += 64)\n'
     '              Mul(scores[p * group * DIM + d], scores[p * group * DIM + d], token_scales[p * DIM + d],\n'
     '                  64, group, {1, 1, 1, 16, 16, 0});\n'
     '          pipe_barrier(PIPE_ALL);\n'
     '        }\n'
     '      }\n'+anchor)
edit(quad,'        // Update softmax statistics in original page order.',
     '        if constexpr (Optimizations & OPT_SHARED_QUERY) {\n'
     '          if (!batch_restore_qk && page.mode == 1 && page.format == 3) {\n'
     '            for (uint32_t d = 0; d < DIM; d += 64)\n'
     '              Mul(page_scores[d], page_scores[d], token_scales[p * DIM + d], 64, group, {1, 1, 1, 16, 16, 0});\n'
     '            pipe_barrier(PIPE_ALL);\n'
     '          }\n'
     '        }\n'
     '        // Update softmax statistics in original page order.')
query=CSRC+'mixed_cube_quad_query.h'
edit(query,'float query_nmse, GM_ADDR routes) {','float query_nmse, GM_ADDR routes, GM_ADDR equalizers = nullptr) {')
edit(query,'countb, gatherb, commandb;','countb, gatherb, commandb, shared_byteb, shared_statb;')
edit(query,'  auto raw = rawb.Get<int8_t>(), qbytes = qbytesb.Get<int8_t>();',
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) {\n'
     '    pipe.InitBuffer(shared_byteb, ROWS * DIM);\n'
     '    pipe.InitBuffer(shared_statb, 16 * sizeof(float));\n'
     '  }\n'
     '  LocalTensor<int8_t> shared_bytes;\n'
     '  LocalTensor<float> shared_stats;\n'
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) { shared_bytes = shared_byteb.Get<int8_t>(); shared_stats = shared_statb.Get<float>(); }\n'
     '  auto raw = rawb.Get<int8_t>(), qbytes = qbytesb.Get<int8_t>();')
edit(query,'  GlobalTensor<float> sk, sv;','  GlobalTensor<float> sk, sv, equalizer_gm;')
edit(query,'  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));',
     '  sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales_v));\n'
     '  if constexpr (Optimizations & OPT_SHARED_QUERY) equalizer_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(equalizers));')
anchor='    for (uint32_t index = 0; index < r.count; ++index) {'
precompute='''    bool shared_query_ok = false;
    float shared_measured = 1.0e30f;
    if constexpr (Optimizations & OPT_SHARED_QUERY) {
      if (r.count) {
        const int32_t owner = bt.GetValue(uint64_t(r.seq) * max_pages);
        if (owner >= 0 && uint32_t(owner) < blocks) {
          DataCopy(meta, equalizer_gm[(uint64_t(owner) * kvheads + r.head) * DIM], DIM);
          pipe_barrier(PIPE_ALL);
          Min(qwork, meta, meta[64], 64);
          Max(work, meta, meta[64], 64);
          pipe_barrier(PIPE_V);
          WholeReduceMin(qstats[64], qwork, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
          WholeReduceMax(qstats[96], work, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
          pipe_barrier(PIPE_ALL);
          const bool valid_equalizer = qstats.GetValue(64) >= 1.0e-5f && qstats.GetValue(96) <= 65504.0f;
          if (valid_equalizer) {
            for (uint32_t d = 0; d < DIM; d += 64)
              Mul(q[d], qraw[d], meta[d], 64, group, {1, 1, 1, 16, 16, 0});
            pipe_barrier(PIPE_V);
            bool single = false;
            shared_measured = QuantizePair(q, tile_float, qwork, qint, qhalf, qbytes, qstats, work,
              group, query_nmse, -1.0f, single, false);
            const float qe = shared_measured < 0 ? -shared_measured : shared_measured;
            shared_query_ok = qe <= query_nmse;
            if (shared_query_ok) {
              DataCopy(shared_bytes, qbytes, 2 * group * DIM);
              Adds(shared_stats, qstats[32], 0.0f, 8);
              Adds(shared_stats[8], qstats[160], 0.0f, 8);
              pipe_barrier(PIPE_ALL);
            }
          }
        }
      }
    }
'''
edit(query,anchor,precompute+anchor)
old='''        const auto prepared = batch_query ? batched[p] : PrepareMixedQuery<uint32_t(Optimizations & 0x7fffffffULL)>'''
new='''        PreparedMixedQuery prepared;
        bool shared_page_ready = false;
        if constexpr (Optimizations & OPT_SHARED_QUERY) {
          const uint32_t tile = r.begin + index * r.width + p;
          const auto page = ReadCubePage(bt, fg, og, r.seq, r.head, tile, max_pages, kvheads, blocks, arena_bytes, true);
          if (!error && page.valid && page.format == 3 && shared_query_ok) {
            const uint32_t physical = uint32_t(bt.GetValue(uint64_t(r.seq) * max_pages + tile));
            const uint32_t valid = r.length - tile * MC_TILE < MC_TILE ? r.length - tile * MC_TILE : MC_TILE;
            prepared = {page.offset, valid, 3, 1, 0, false, (uint64_t(physical) * kvheads + r.head) * DIM};
            DataCopy(gqi, shared_bytes, 2 * group * DIM);
            shared_page_ready = true;
            ++quant_tiles; ++query_pair_tiles;
            const float qe = shared_measured < 0 ? -shared_measured : shared_measured;
            if (shared_measured < 0) { ++query_certificates; maximum_query_bound = qe > maximum_query_bound ? qe : maximum_query_bound; }
            else maximum_query_error = qe > maximum_query_error ? qe : maximum_query_error;
          }
        }
        if (!shared_page_ready) prepared = batch_query ? batched[p] : PrepareMixedQuery<uint32_t(Optimizations & 0x7fffffffULL)>'''
edit(query,old,new)
edit(query,'          if (batch_query) {\n            // Gather keeps',
     '          if (shared_page_ready) {\n'
     '            Adds(local.ReinterpretCast<float>()[QUERY_RELAY_HIGH / 4], shared_stats, 0.0f, 8);\n'
     '            Adds(local.ReinterpretCast<float>()[QUERY_RELAY_LOW / 4], shared_stats[8], 0.0f, 8);\n'
     '          } else if (batch_query) {\n            // Gather keeps')
ops='vllm_ascend/ops/pspkv_mixed.py'
edit(ops,'        "group4_chunk_plain": 3300335873951,',
     '        "group4_chunk_plain": 3300335873951,\n'+'\n'.join(f'        "{n}": {v},' for n,v in presets.items()))
edit(ops,'    writable: bool = True','    writable: bool = True\n    key_equalizers: torch.Tensor | None = None')
edit(ops,'def make_mixed_cache(pages, kv_heads, device, *, key_arena=None, value_arena=None):',
     'def make_mixed_cache(pages, kv_heads, device, *, key_arena=None, value_arena=None, equalized=False):')
edit(ops,'        errors=torch.full((pages, kv_heads, 8), torch.nan, dtype=torch.float32, device=device),',
     '        errors=torch.full((pages, kv_heads, 8), torch.nan, dtype=torch.float32, device=device),\n'
     '        key_equalizers=torch.zeros(pages, kv_heads, HEAD_DIM, dtype=torch.float32, device=device) if equalized else None,')
edit(ops,'    decode = workspace.decode\n    route_args = ()',
     '    decode = workspace.decode\n'
     '    shared = bool(policy.optimization_flags & (1 << 42)) and (policy.int8_qk or policy.int8_pv)\n'
     '    if shared != (cache.key_equalizers is not None):\n'
     '        raise ValueError("Equalized cache and shared-query decoder must be selected together")\n'
     '    if shared and (not policy.int8_qk or not policy.int8_pv or policy.int8_components != 2\n'
     '                   or min(policy.max_query_nmse, policy.max_probability_nmse) < 1e-5\n'
     '                   or query.shape[1] // cache.kv_heads > 2):\n'
     '        raise NotImplementedError("Shared Q requires paired QK/PV, GQA<=2 and Q/P NMSE>=1e-5")\n'
     '    route_args = ()')
edit(ops,'            op = torch.ops.pspkv_ascend_mixed.cube_pair_opt',
     '            op = torch.ops.pspkv_ascend_mixed.cube_sharedq_opt if shared else torch.ops.pspkv_ascend_mixed.cube_pair_opt\n'
     '            if shared: route_args = (*route_args, cache.key_equalizers)')
edit(ops,'            if code not in (0, 1) or (tokens < PAGE_SIZE and code != 0):',
     '            if code not in ((0, 1, 3) if cache.key_equalizers is not None else (0, 1)) or (tokens < PAGE_SIZE and code != 0):')
edit(ops,'    live_pages = tuple(live_pages)',
     '    if cache.key_equalizers is not None:\n        raise NotImplementedError("Compaction of equalized caches needs owner remapping")\n'
     '    live_pages = tuple(live_pages)')
for name,data in files.items(): (ROOT/name).write_text(data)
(BASE/'equalized-presets.json').write_text(json.dumps(presets,indent=2)+'\n')
print('Updated isolated reader',len(files),'files',presets)
