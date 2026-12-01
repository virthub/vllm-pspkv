"""Add guarded analytical pair certificates and binary-scale alternatives."""

import hashlib
import json
import tarfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent / 'vllm-ascend-decode'
manifest = json.loads((BASE / 'before-sha256.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
files = {}


def edit(name, before, after, count=1):
    data = files.get(name, (ROOT / name).read_text())
    assert data.count(before) == count, (name, before[:90], data.count(before), count)
    files[name] = data.replace(before, after)


CSRC = 'csrc/attention/pspkv_decode/'
ASC = CSRC + 'mixed_cube.asc'
VECTOR = CSRC + 'mixed_cube_vector.h'
QUERY = CSRC + 'mixed_cube_quad_query.h'
QUAD = CSRC + 'mixed_cube_quad.h'
CQ, CP, BQ, BP = (1 << i for i in (36, 37, 38, 39))
BASE_FLAGS = 46898278303
presets = {
    'group4_cert_q': BASE_FLAGS | CQ,
    'group4_cert_p': BASE_FLAGS | CP,
    'group4_cert_qp': BASE_FLAGS | CQ | CP,
    'group4_binary_q': BASE_FLAGS | BQ,
    'group4_binary_p': BASE_FLAGS | BP,
    'group4_binary_qp': BASE_FLAGS | BQ | BP,
    'group4_binary_qp_plain': 1800990623 | BQ | BP,
}
edit(ASC, 'constexpr uint64_t OPT_QUAD_EXCHANGE = uint64_t(1) << 35;',
     'constexpr uint64_t OPT_QUAD_EXCHANGE = uint64_t(1) << 35;\n'
     'constexpr uint64_t OPT_PAIR_CERT_Q = uint64_t(1) << 36, OPT_PAIR_CERT_P = uint64_t(1) << 37;\n'
     'constexpr uint64_t OPT_PAIR_BINARY_Q = uint64_t(1) << 38, OPT_PAIR_BINARY_P = uint64_t(1) << 39;')
edit(ASC, 'optimizations == 68373114783,',
     'optimizations == 68373114783 ||\n              ' + ' || '.join(f'optimizations == {v}' for v in presets.values()) + ',')
edit(ASC, '    case 68373114783: launch(std::integral_constant<uint64_t, 68373114783>{}); break;',
     '    case 68373114783: launch(std::integral_constant<uint64_t, 68373114783>{}); break;\n'
     + '\n'.join(f'    case {v}: launch(std::integral_constant<uint64_t, {v}>{{}}); break;' for v in presets.values()))
edit(VECTOR, '#pragma once\n', '#pragma once\n#include "mixed_cube_pair_guard.h"\n')
edit(VECTOR, 'template <bool VectorCertificate = false>\n__aicore__ inline float QuantizePair',
     'template <bool VectorCertificate = false, bool AnalyticCertificate = false, bool BinaryScale = false>\n__aicore__ inline float QuantizePair')
edit(VECTOR, '  single_component = false;\n  if (!supplied_max) {',
     '  static_assert(!BinaryScale || AnalyticCertificate, "Binary scales require the analytical guard");\n'
     '  single_component = false;\n'
     '  bool certified = false;\n'
     '  if constexpr (AnalyticCertificate)\n'
     '    certified = PairCertificateDomain(source, residual, work, stats, group, certificate_budget, single_budget, supplied_max, BinaryScale);\n'
     '  if (!supplied_max && !certified) {')
start = '  Muls(stats[32], stats, 1.0f / 127.0f, group);\n  pipe_barrier(PIPE_V);\n  // Q/P scales'
stop = '  Cast(integers, work, RoundMode::CAST_RINT, group * DIM);'
data = files[VECTOR]
begin = data.index(start)
end = data.index(stop, begin)
old = data[begin:end]
new = '''  if (BinaryScale && certified) {
    PairBinaryScales(stats, group);
    Brcb(broadcast, stats[64], (group + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    for (uint32_t d = 0; d < DIM; d += 64)
      Mul(work[d], source[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
    pipe_barrier(PIPE_V);
  } else {
    Muls(stats[32], stats, 1.0f / 127.0f, group);
    pipe_barrier(PIPE_V);
    // Q/P scales remain FP32; preserve the original encoder on fallback.
    Maxs(stats[32], stats[32], 1.0e-30f, group);
    pipe_barrier(PIPE_V);
    Muls(stats[160], stats[32], 1.0f / 128.0f, group);
    Brcb(broadcast, stats[32], (group + 7) / 8, {1, 8});
    pipe_barrier(PIPE_V);
    for (uint32_t d = 0; d < DIM; d += 64)
      Div(work[d], source[d], broadcast, 64, group, {1, 1, 0, 16, 16, 1});
    pipe_barrier(PIPE_V);
    Mins(work, work, 127.0f, group * DIM);
    pipe_barrier(PIPE_V);
    Maxs(work, work, -127.0f, group * DIM);
    pipe_barrier(PIPE_V);
  }
'''
edit(VECTOR, old, new)
edit(VECTOR, '  Cast(work, integers, RoundMode::CAST_NONE, group * DIM);\n  Cast(residual, halfq, RoundMode::CAST_NONE, group * DIM);',
     '  if (!certified) {\n'
     '    Cast(work, integers, RoundMode::CAST_NONE, group * DIM);\n'
     '    Cast(residual, halfq, RoundMode::CAST_NONE, group * DIM);\n'
     '  }')
anchor = '  Cast(bytes[group * DIM], halfq[group * DIM], RoundMode::CAST_TRUNC, group * DIM);\n  pipe_barrier(PIPE_V);'
edit(VECTOR, anchor, anchor + '\n'
     '  if (certified) {\n'
     '    Duplicate(stats[224], PAIR_ANALYTIC_BOUND, group);\n'
     '    pipe_barrier(PIPE_ALL);\n'
     '    return -PAIR_ANALYTIC_BOUND;\n'
     '  }')
edit(VECTOR, '    if constexpr (VectorCertificate) stats.SetValue(224 + h, bound);',
     '    if constexpr (VectorCertificate || AnalyticCertificate) stats.SetValue(224 + h, bound);')
edit(VECTOR, '    if constexpr (VectorCertificate) pipe_barrier(PIPE_ALL);',
     '    if constexpr (VectorCertificate || AnalyticCertificate) pipe_barrier(PIPE_ALL);')
q_call = 'QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0>(q,'
q_new = 'QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,\n            (Optimizations & (OPT_PAIR_CERT_Q | OPT_PAIR_BINARY_Q)) != 0,\n            (Optimizations & OPT_PAIR_BINARY_Q) != 0>(q,'
edit(QUERY, q_call, q_new)
edit(QUERY, 'GroupPairError(qstats[p * group], group, query_nmse, (Optimizations & OPT_QUAD_VECTOR_GUARD) != 0)',
     'GroupPairError(qstats[p * group], group, query_nmse,\n              (Optimizations & (OPT_QUAD_VECTOR_GUARD | OPT_PAIR_CERT_Q | OPT_PAIR_BINARY_Q)) != 0)')
edit(QUAD, 'QuantizePair(page_scores,',
     'QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,\n            (Optimizations & (OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P)) != 0,\n            (Optimizations & OPT_PAIR_BINARY_P) != 0>(page_scores,')
edit(QUAD, 'QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0>(scores,',
     'QuantizePair<(Optimizations & OPT_QUAD_VECTOR_GUARD) != 0,\n          (Optimizations & (OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P)) != 0,\n          (Optimizations & OPT_PAIR_BINARY_P) != 0>(scores,')
edit(QUAD, 'GroupPairError(qstats[p * group], group, probability_nmse, (Optimizations & OPT_QUAD_VECTOR_GUARD) != 0)',
     'GroupPairError(qstats[p * group], group, probability_nmse,\n            (Optimizations & (OPT_QUAD_VECTOR_GUARD | OPT_PAIR_CERT_P | OPT_PAIR_BINARY_P)) != 0)')
edit('vllm_ascend/ops/pspkv_mixed.py', '        "group4_exchange_ring_pipe_value": 68373114783,',
     '        "group4_exchange_ring_pipe_value": 68373114783,\n'
     + '\n'.join(f'        "{n}": {v},' for n,v in presets.items()))
test = 'tests/ut/ops/test_pspkv_mixed.py'
edit(test, '            ("group4_exchange_ring_pipe_value", 68373114783),',
     '            ("group4_exchange_ring_pipe_value", 68373114783),\n'
     + '\n'.join(f'            ("{n}", {v}),' for n,v in presets.items()))
edit(test, '            "group4_exchange_ring_pipe_value",',
     '            "group4_exchange_ring_pipe_value",\n'
     + '\n'.join(f'            "{n}",' for n in presets))
verify = 'benchmarks/verify_pspkv_mixed_cube.py'
for indent in (' '*20, ' '*16):
    edit(verify, '\n' + indent + '"group4_exchange_ring_pipe_value",',
         '\n' + indent + '"group4_exchange_ring_pipe_value",\n'
         + '\n'.join(indent + f'"{n}",' for n in presets))
bench = 'benchmarks/bench_pspkv_mixed_cube_vllm.py'
edit(bench, '            "group4_exchange_ring_pipe_value",',
     '            "group4_exchange_ring_pipe_value",\n'
     + '\n'.join(f'            "{n}",' for n in presets))
edit('benchmarks/run_pspkv_mixed_opt.sh', '|group4_exchange_ring_pipe_value)',
     '|group4_exchange_ring_pipe_value|' + '|'.join(presets) + ')', count=2)
edit('benchmarks/capture_pspkv_mixed_opt_environment.py', '            "mixed_cube_value_probe.asc",',
     '            "mixed_cube_value_probe.asc",\n            "mixed_cube_pair_guard.h",\n            "mixed_cube_pair_probe.asc",')
edit('benchmarks/capture_pspkv_mixed_opt_environment.py', '            "verify_pspkv_value_load.py",',
     '            "verify_pspkv_value_load.py",\n            "verify_pspkv_pair_codec.py",')
for name, data in files.items():
    (ROOT / name).write_text(data)
(BASE / 'presets-r1.json').write_text(json.dumps(presets, indent=2) + '\n')
print('Updated', len(files), 'files', presets)
