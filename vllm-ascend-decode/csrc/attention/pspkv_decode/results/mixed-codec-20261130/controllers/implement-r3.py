from pathlib import Path
import json
root=Path('vllm-ascend-decode'); kernels=root/'csrc/attention/pspkv_decode'
base=46898278303; chunk=3345433161631
presets={'group4_fixed2':base|(1<<43),'group4_vscale_batch':base|(1<<44),'group4_fixed2_vscale_batch':base|(1<<43)|(1<<44),'group4_fixed2_chunk':chunk|(1<<43)}
p=kernels/'mixed_cube.asc';s=p.read_text()
s=s.replace('constexpr uint32_t QUERY_RELAY_OFF', 'constexpr uint64_t OPT_QUAD_FIXED2 = uint64_t(1) << 43, OPT_QUAD_V_SCALE_BATCH = uint64_t(1) << 44;\nconstexpr uint32_t QUERY_RELAY_OFF',1)
a=s.index('      if (q.size(1) / formats.size(1) <= 2 && (int8_qk || int8_pv))')
b=s.index('\n      else\n      pspkv_mixed_cube::MixedGroupedCube<14217119>',a)
old=s[a:b]
launch=old[old.index('        pspkv_mixed_cube::MixedQuadCube'):].replace('MixedQuadCube<flags>','MixedQuadCube<flags, fixed_group>')
new='''      if (q.size(1) / formats.size(1) <= 2 && (int8_qk || int8_pv)) {
        auto launch_quad = [&](auto group_tag) {
          constexpr uint32_t fixed_group = decltype(group_tag)::value;
'''+launch+'''
        };
        if constexpr (flags & pspkv_mixed_cube::OPT_QUAD_FIXED2) {
          if (q.size(1) / formats.size(1) == 2) launch_quad(std::integral_constant<uint32_t, 2>{});
          else launch_quad(std::integral_constant<uint32_t, 0>{});
        } else launch_quad(std::integral_constant<uint32_t, 0>{});
      }'''
s=s[:a]+new+s[b:]
needle='optimizations == 3300335873951,'
assert s.count(needle)==1
s=s.replace(needle,needle[:-1]+''.join(' || optimizations == '+str(v) for v in presets.values())+',')
needle='    default: TORCH_CHECK(false, "Unknown mixed Cube specialization");'
# Append immediately after the last existing launch case.
marker='    case 3300335873951: launch(std::integral_constant<uint64_t, 3300335873951>{}); break;'
assert marker in s
s=s.replace(marker,marker+'\n'+''.join(f'    case {v}: launch(std::integral_constant<uint64_t, {v}>{{}}); break;\n' for v in presets.values()).rstrip())
p.write_text(s)
for filename in ('mixed_cube_quad.h','mixed_cube_quad_query.h','mixed_cube_quad_worker.h'):
 p=kernels/filename;s=p.read_text()
 assert s.count('template <uint64_t Optimizations>')==1
 s=s.replace('template <uint64_t Optimizations>','template <uint64_t Optimizations, uint32_t FixedGroup = 0>')
 assert s.count('group = heads / kvheads')==1
 s=s.replace('group = heads / kvheads','group = FixedGroup ? FixedGroup : heads / kvheads')
 if filename=='mixed_cube_quad.h':
  s=s.replace('QuadCubeWorker<Optimizations>','QuadCubeWorker<Optimizations, FixedGroup>').replace('QuadQueryWorker<Optimizations>','QuadQueryWorker<Optimizations, FixedGroup>')
  needle='''      } else for (uint32_t p = 0; p < count; ++p) {'''
  assert s.count(needle)==1
  s=s.replace(needle,'''      } else {
      const bool batch_value_scale = (Optimizations & OPT_QUAD_V_SCALE_BATCH) && batch_restore_pv;
      if (batch_value_scale) {
        // Identical per-element Mul; only independent pages are batched.
        // Alpha multiplication and Add retain the original page order.
        for (uint32_t h = 0; h < group; ++h)
          for (uint32_t d = 0; d < DIM; d += 64)
            Mul(result[h * DIM + d], result[h * DIM + d], value_scales[d],
                64, count, {1, 1, 1, uint8_t(group * 16), uint8_t(group * 16), 16});
        pipe_barrier(PIPE_ALL);
      }
      for (uint32_t p = 0; p < count; ++p) {''')
  old='''          for (uint32_t d = 0; d < DIM; d += 64)
            Mul(page_result[d], page_result[d], value_scales[p * DIM + d], 64, group, {1, 1, 1, 16, 16, 0});'''
  assert s.count(old)==1;s=s.replace(old,old.replace('          for','          if (!batch_value_scale) for',1))
  needle='''        Add(acc, acc, page_result, group * DIM);
        pipe_barrier(PIPE_ALL);
      }
    }
    const uint32_t error'''
  assert needle in s;s=s.replace(needle,needle.replace('      }\n    }','      }\n      }\n    }'))
 p.write_text(s)
p=root/'vllm_ascend/ops/pspkv_mixed.py';s=p.read_text();marker='        "group4_chunk_plain": 3300335873951,';assert marker in s
s=s.replace(marker,marker+'\n'+''.join(f'        "{name}": {v},\n' for name,v in presets.items()).rstrip());p.write_text(s)
p=root/'benchmarks/run_pspkv_mixed_opt.sh';s=p.read_text();s=s.replace('|group4_chunk_plain)', '|group4_chunk_plain|'+ '|'.join(presets)+')');p.write_text(s)
for path in ('tests/ut/ops/test_pspkv_mixed.py','benchmarks/verify_pspkv_mixed_cube.py'):
 p=root/path;s=p.read_text();lines=s.splitlines();out=[]
 for line in lines:
  out.append(line)
  if '"group4_chunk_plain"' not in line:continue
  indent=line[:len(line)-len(line.lstrip())]
  if '("group4_chunk_plain",' in line:
   out.extend(f'{indent}("{name}", {value}),' for name,value in presets.items())
  else:out.extend(f'{indent}"{name}",' for name in presets)
 p.write_text('\n'.join(out)+'\n')
Path('.tmp_mixed_codec_20261130/presets-r3.json').write_text(json.dumps(presets,indent=2)+'\n')
print(presets)
