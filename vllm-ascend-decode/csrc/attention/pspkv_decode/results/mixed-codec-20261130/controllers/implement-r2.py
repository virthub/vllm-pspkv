"""Change the online update unit to a four-page chunk without changing KV format."""

import hashlib
import json
import tarfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent / 'vllm-ascend-decode'
manifest = json.loads((BASE / 'source-r1-sha256.json').read_text())
for name, digest in manifest.items():
    if name.endswith('mixed_cube_quad_softmax.h'):
        with tarfile.open(BASE / 'source-r1-final.tar.gz') as archive:
            assert (ROOT / name).read_bytes().startswith(archive.extractfile(name).read())
    else:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
files = {}


def edit(name, before, after, count=1):
    data = files.get(name, (ROOT / name).read_text())
    assert data.count(before) == count, (name, before[:90], data.count(before), count)
    files[name] = data.replace(before, after)


CSRC = 'csrc/attention/pspkv_decode/'
SM, ACC, CQ, CP, BQ, BP = (1 << i for i in (40, 41, 36, 37, 38, 39))
presets = {
    'group4_chunk_softmax': 46898278303 | SM,
    'group4_chunk': 46898278303 | SM | ACC,
    'group4_chunk_cert': 46898278303 | SM | ACC | CQ | CP,
    'group4_chunk_binary': 46898278303 | SM | ACC | BQ | BP,
    'group4_chunk_plain': 1800990623 | SM | ACC,
}
asc = CSRC + 'mixed_cube.asc'
edit(asc, 'constexpr uint64_t OPT_PAIR_BINARY_Q = uint64_t(1) << 38, OPT_PAIR_BINARY_P = uint64_t(1) << 39;',
     'constexpr uint64_t OPT_PAIR_BINARY_Q = uint64_t(1) << 38, OPT_PAIR_BINARY_P = uint64_t(1) << 39;\n'
     'constexpr uint64_t OPT_QUAD_CHUNK_SM = uint64_t(1) << 40, OPT_QUAD_CHUNK_ACC = uint64_t(1) << 41;')
edit(asc, 'optimizations == 826434711455,',
     'optimizations == 826434711455 ||\n              ' + ' || '.join(f'optimizations == {v}' for v in presets.values()) + ',')
edit(asc, '    case 826434711455: launch(std::integral_constant<uint64_t, 826434711455>{}); break;',
     '    case 826434711455: launch(std::integral_constant<uint64_t, 826434711455>{}); break;\n'
     + '\n'.join(f'    case {v}: launch(std::integral_constant<uint64_t, {v}>{{}}); break;' for v in presets.values()))
quad = CSRC + 'mixed_cube_quad.h'
edit(quad, '(QUAD_PAGES * 8 + 8 + ((Optimizations & OPT_QUAD_RESTORE) ? 2 * ROWS : 0)) * sizeof(uint32_t)',
     '(QUAD_PAGES * 8 + 8 + ((Optimizations & OPT_QUAD_RESTORE) ? 2 * ROWS : 0) + ((Optimizations & OPT_QUAD_CHUNK_SM) ? MAX_GROUP : 0)) * sizeof(uint32_t)')
edit(quad, '  LocalTensor<uint32_t> exchange_indices;',
     '  if constexpr (Optimizations & OPT_QUAD_CHUNK_SM) {\n'
     '    for (uint32_t h = 0; h < MAX_GROUP; ++h)\n'
     '      gather_indices.SetValue(QUAD_PAGES * 8 + 8 + 2 * ROWS + h, (h % group) * sizeof(float));\n'
     '    pipe_barrier(PIPE_ALL);\n'
     '  }\n'
     '  LocalTensor<uint32_t> exchange_indices;')
edit(quad, '      if (batch_softmax)\n        QuadSoftmaxBatch',
     '      const bool chunk_softmax = (Optimizations & OPT_QUAD_CHUNK_SM) && batch_softmax;\n'
     '      if (chunk_softmax)\n'
     '        QuadSoftmaxChunk(scores, state, work, qstats, alphas,\n'
     '          gather_indices[QUAD_PAGES * 8 + 8 + 2 * ROWS], group, scale);\n'
     '      else if (batch_softmax)\n        QuadSoftmaxBatch')
edit(quad, '        Gather(qstats, pstats_all, gather_indices[QUAD_PAGES * 8], 0, QUAD_PAGES * group);',
     '        if (chunk_softmax) Adds(qstats, qstats[224], 0.0f, QUAD_PAGES * group);\n'
     '        else Gather(qstats, pstats_all, gather_indices[QUAD_PAGES * 8], 0, QUAD_PAGES * group);')
edit(quad, '      for (uint32_t p = 0; p < count; ++p) {\n        const auto& page = prepared[p];\n        auto pstats = pstats_all[p * 256];\n        const uint32_t output_row',
     '      if ((Optimizations & OPT_QUAD_CHUNK_ACC) && chunk_softmax && batch_restore_pv) {\n'
     '        QuadAccumulateChunk(acc, result, value_scales, work, alphas, group);\n'
     '      } else for (uint32_t p = 0; p < count; ++p) {\n        const auto& page = prepared[p];\n        auto pstats = pstats_all[p * 256];\n        const uint32_t output_row')
edit('vllm_ascend/ops/pspkv_mixed.py', '        "group4_binary_qp_plain": 826434711455,',
     '        "group4_binary_qp_plain": 826434711455,\n' + '\n'.join(f'        "{n}": {v},' for n,v in presets.items()))
test = 'tests/ut/ops/test_pspkv_mixed.py'
edit(test, '            ("group4_binary_qp_plain", 826434711455),',
     '            ("group4_binary_qp_plain", 826434711455),\n' + '\n'.join(f'            ("{n}", {v}),' for n,v in presets.items()))
edit(test, '            "group4_binary_qp_plain",',
     '            "group4_binary_qp_plain",\n' + '\n'.join(f'            "{n}",' for n in presets))
for indent in (' '*20, ' '*16):
    edit('benchmarks/verify_pspkv_mixed_cube.py', '\n' + indent + '"group4_binary_qp_plain",',
         '\n' + indent + '"group4_binary_qp_plain",\n' + '\n'.join(indent + f'"{n}",' for n in presets))
edit('benchmarks/bench_pspkv_mixed_cube_vllm.py', '            "group4_binary_qp_plain",',
     '            "group4_binary_qp_plain",\n' + '\n'.join(f'            "{n}",' for n in presets))
edit('benchmarks/run_pspkv_mixed_opt.sh', '|group4_binary_qp_plain)',
     '|group4_binary_qp_plain|' + '|'.join(presets) + ')', count=2)
prefix = 'benchmarks/verify_pspkv_quad_prefix.py'
edit(prefix, 'def one_case(api, group, splits, names):', 'def one_case(api, group, splits, names, tolerant=False):')
edit(prefix, '                torch.testing.assert_close(ws.decode.output.cpu(), old, atol=0, rtol=0)\n                torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), old_lse, atol=0, rtol=0)',
     '                torch.testing.assert_close(ws.decode.output.cpu(), old, atol=0.004 if tolerant else 0, rtol=0.001 if tolerant else 0)\n'
     '                torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), old_lse, atol=0.008 if tolerant else 0, rtol=0.0005 if tolerant else 0)\n'
     '                if tolerant and length:\n'
     '                    ref, ref_lse = reference(query * factor, table_cpu, [length], dense, group)\n'
     '                    torch.testing.assert_close(ws.decode.output.cpu(), ref, atol=0.004, rtol=0.03)\n'
     '                    torch.testing.assert_close(ws.decode.logsumexp[..., 0].cpu(), ref_lse, atol=0.008, rtol=0.005)')
edit(prefix, '    parser.add_argument("--output", type=Path, required=True)',
     '    parser.add_argument("--output", type=Path, required=True)\n'
     '    parser.add_argument("--tolerant", action="store_true", help="Compare reassociated/alternative codecs against FP32 attention too")')
edit(prefix, 'one_case(api, group, splits, args.optimizations.split(","))',
     'one_case(api, group, splits, args.optimizations.split(","), args.tolerant)')
for name,data in files.items(): (ROOT/name).write_text(data)
(BASE/'presets-r2.json').write_text(json.dumps(presets,indent=2)+'\n')
print('Updated',len(files),'files',presets)
