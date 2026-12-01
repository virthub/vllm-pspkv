"""Check recorded numerical, replay and source evidence independently."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
args = parser.parse_args()
root = args.root


def read(name):
    return json.loads((root / name).read_text())


group = read('group-final-exact-full.json')
assert group['passed'] and len(group['checks']) == 3420
assert all(c['max_abs_old'] == 0 for c in group['checks'])
names = {c['optimization'] for c in group['checks']}
assert len(names) == 19
replay = read('group-final-replay.json')
assert replay['passed'] and len(replay['records']) == 228
assert set(replay['lifecycle']) == names
assert all(r['replays'] == 8 and r['old_page_controls_poisoned_and_untouched'] for r in replay['records'])
for name, record in replay['lifecycle'].items():
    assert record['writer']['writer_graph_seal_and_new_fp16_tail']
    scratch = record['scratch']
    assert scratch['quad_int8_path'] and scratch['page_count'] == 41
    assert scratch['guards_unchanged'] and scratch['scratch_bytes'] == 10 * 1024**2
prefix = read('prefix-final.json')
assert prefix['passed'] and len(prefix['cases']) == 1596
general = read('verify-final-full.json')
assert len(general['checks']) == 8000
for name in names:
    assert general['stream_graph'][name]['scratch']['quad_int8_path']
    assert general['stream_graph'][name]['scratch']['guards_unchanged']
probe = read('value-load-final.json')
assert probe['passed'] and len(probe['cases']) == 76
assert all(c['max_abs'] == 0 and c.get('extra_writes', 0) == 0 for c in probe['cases'])
# Preserve the unsupported GQA=1 experiment as a negative result.
negative = read('value-load-probe-r3b.json')
failed = [c for c in negative['cases'] if c['max_abs'] or c.get('extra_writes', 0)]
assert not negative['passed'] and len(failed) == 4
assert all(c['kind'] == 'qk_exchange' and c['rows'] == 2 and c['batched'] for c in failed)
env = read('environment-validation.json')
old_sha = '91163223b3414d153085754d3c473008402fa81a3f31bad788f86a70477fc40b'
assert env['library_sha256']['libpspkv-mixed-cube-previous.so'] == old_sha
assert env['library_sha256']['libpspkv-ring-r3.so'] == env['library_sha256']['libpspkv-mixed-cube.so']
assert env['library_sha256']['libpspkv-value-probe.so'] == probe['library_sha256']
result = dict(passed=True, main_npu_checks=len(general['checks']), bitwise_cases=len(group['checks']),
              mutation_cases=len(replay['records']), replays_per_mutation=8, lifecycle_presets=len(names),
              prefix_cases=len(prefix['cases']), cpu_int32_primitive_cases=len(probe['cases']),
              unsupported_gqa1_probe_failures=len(failed), libraries=env['library_sha256'])
(root / 'validation-summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
