"""Select one candidate using both fixed, model-matched long-input shapes."""

import hashlib
import json
import math
from pathlib import Path

root = Path('/results')
names = ('group2_compact', 'group2_direct_compact', 'group2_exchange', 'group2_direct_exchange')
scores = []
for name in names:
    gains = []
    for batch, splits in ((1, 5), (8, 8)):
        data = json.loads((root / f'screen-r3-s{splits}.json').read_text())
        case = next(r for r in data['records'] if r['batch'] == batch and r['input_tokens'] == 32768)
        base = case['ms']['selected_int8_pair_qk_pv_group2']
        candidate = case['ms']['selected_int8_pair_qk_pv_' + name]
        gains.append(1 - candidate / base)
    scores.append(dict(name=name, time_reduction_pct=[100*x for x in gains], score=math.prod(1/(1-x) for x in gains)**0.5))
selected = max(scores, key=lambda r: r['score'])['name']
(root / 'selection.json').write_text(json.dumps(dict(selected=selected, operator_only=True, candidates=scores), indent=2)+'\n')
(root / 'selected-preset.txt').write_text(selected+'\n')
lines=[]
for name in ('libpspkv-mixed-cube.so', 'libpspkv-mixed-cube-previous.so'):
    path=Path('/assets')/name
    lines.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path)+'\n')
(root / 'selected-libraries-container.sha256').write_text(''.join(lines))
print(selected, flush=True)
