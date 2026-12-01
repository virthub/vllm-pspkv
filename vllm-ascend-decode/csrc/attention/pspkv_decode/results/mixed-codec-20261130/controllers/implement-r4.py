from pathlib import Path
import hashlib,json,tarfile
r=Path('vllm-ascend-decode');t=Path('.tmp_mixed_codec_20261130');k=r/'csrc/attention/pspkv_decode'
base=46898278303; unity=1<<45
presets={'group4_unity':base|unity,'group4_fixed2_unity':base|unity|(1<<43),'group4_vscale_batch_unity':base|unity|(1<<44),'group4_fixed2_vscale_batch_unity':base|unity|(1<<43)|(1<<44)}
p=k/'mixed_cube.asc';s=p.read_text();s=s.replace('constexpr uint32_t QUERY_RELAY_OFF','constexpr uint64_t OPT_QUAD_UNITY_ACC = uint64_t(1) << 45;\nconstexpr uint32_t QUERY_RELAY_OFF',1)
marker='optimizations == 12141526183839,';assert marker in s;s=s.replace(marker,marker[:-1]+''.join(' || optimizations == '+str(v) for v in presets.values())+',')
marker='    case 12141526183839: launch(std::integral_constant<uint64_t, 12141526183839>{}); break;';assert marker in s;s=s.replace(marker,marker+'\n'+''.join(f'    case {v}: launch(std::integral_constant<uint64_t, {v}>{{}}); break;\n' for v in presets.values()).rstrip());p.write_text(s)
p=k/'mixed_cube_quad.h';s=p.read_text()
start=s.index('          Brcb(work, alphas[p * 32]');end=s.index('\n          Add(acc, acc, page_result',start)
original=s[start:end]
s=s[:start]+'''          bool unity_alpha = false;
          if constexpr (Optimizations & OPT_QUAD_UNITY_ACC) {
            // The preceding PIPE_ALL makes Scalar reads of Vector alphas safe.
            // Multiplication by an exactly-one alpha preserves every FP32 bit.
            unity_alpha = alphas.GetValue(p * 32) == 1.0f;
            for (uint32_t h = 1; h < group; ++h)
              unity_alpha &= alphas.GetValue(p * 32 + h) == 1.0f;
          }
          if (!unity_alpha) {
'''+ '\n'.join('  '+line for line in original.splitlines())+'''
          }'''+s[end:]
p.write_text(s)
p=r/'vllm_ascend/ops/pspkv_mixed.py';s=p.read_text();marker='        "group4_fixed2_chunk": 12141526183839,';assert marker in s;s=s.replace(marker,marker+'\n'+''.join(f'        "{name}": {v},\n' for name,v in presets.items()).rstrip());p.write_text(s)
p=r/'benchmarks/run_pspkv_mixed_opt.sh';s=p.read_text();s=s.replace('|group4_fixed2_chunk)', '|group4_fixed2_chunk|'+ '|'.join(presets)+')');p.write_text(s)
for path in ('tests/ut/ops/test_pspkv_mixed.py','benchmarks/verify_pspkv_mixed_cube.py'):
 p=r/path;s=p.read_text();out=[]
 for line in s.splitlines():
  out.append(line)
  if '"group4_fixed2_chunk"' not in line:continue
  indent=line[:len(line)-len(line.lstrip())]
  if '("group4_fixed2_chunk",' in line:out.extend(f'{indent}("{name}", {value}),' for name,value in presets.items())
  else:out.extend(f'{indent}"{name}",' for name in presets)
 p.write_text('\n'.join(out)+'\n')
(t/'presets-r4.json').write_text(json.dumps(presets,indent=2)+'\n')
files=json.loads((t/'source-r3-sha256.json').read_text())
out={p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in files}
(t/'source-r4-sha256.json').write_text(json.dumps(out,indent=2)+'\n')
with tarfile.open(t/'overlay-r4.tar.gz','w:gz') as z:
 for p in out:z.add(r/p,arcname=p)
print(presets)
