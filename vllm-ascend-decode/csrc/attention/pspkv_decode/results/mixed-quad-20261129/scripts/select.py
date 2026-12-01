"""Select using the two fixed model-matched operator workloads."""
import hashlib
import json
import math
from pathlib import Path

root = Path('/results')
names = ('group4', 'group4_prefetch', 'group4_rect', 'group4_events')
scores = []
for name in names:
    gains = []
    for batch, splits in ((1, 5), (8, 8)):
        data = json.loads((root / f'screen-r2-s{splits}.json').read_text())
        case = next(r for r in data['records'] if r['batch'] == batch and r['input_tokens'] == 32768)
        base = case['ms']['selected_int8_pair_qk_pv_group2_direct_exchange']
        candidate = case['ms']['selected_int8_pair_qk_pv_' + name]
        gains.append(1 - candidate / base)
    scores.append(dict(name=name, time_reduction_pct=[100*x for x in gains], score=math.prod(1/(1-x) for x in gains)**0.5))
selected = max(scores, key=lambda r: r['score'])['name']
assert all(x > 0 for x in next(r for r in scores if r['name'] == selected)['time_reduction_pct'])
(root / 'selection.json').write_text(json.dumps(dict(selected=selected, baseline='group2_direct_exchange', operator_only=True, candidates=scores), indent=2)+'\n')
(root / 'selected-preset.txt').write_text(selected+'\n')
lines = []
for name in ('libpspkv-mixed-cube.so', 'libpspkv-mixed-cube-previous.so'):
    path = Path('/assets') / name
    lines.append(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + str(path) + '\n')
(root / 'selected-libraries-container.sha256').write_text(''.join(lines))
print(selected, flush=True)
