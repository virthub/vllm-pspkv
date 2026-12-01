"""Select from repeat fixed-workload audits, without changing split counts."""

import hashlib
import json
import math
from pathlib import Path

root = Path('/results')
baseline = 'group4_command'
names = (
    'group4_value',
    'group4_banks_events_value',
    'group4_exchange_banks_events_value',
    'group4_exchange_banks_pipe_value',
    'group4_exchange_ring_pipe_value',
)
scores = []
for name in names:
    ratios = []
    audits = []
    for trial in ('screen-r3', 'audit-forward', 'audit-reverse'):
        for batch in (1, 8):
            d = json.loads((root / f'{trial}-b{batch}.json').read_text())
            case = d['records'][0]
            assert (case['batch'], case['input_tokens']) == (batch, 32768)
            assert case['splits'] == (5 if batch == 1 else 8)
            old = case['ms']['selected_int8_pair_qk_pv_' + baseline]
            new = case['ms']['selected_int8_pair_qk_pv_' + name]
            ratios.append(new / old)
            audits.append(dict(trial=trial, batch=batch, old_ms=old, new_ms=new,
                               time_reduction_pct=100 * (1 - new / old)))
    scores.append(dict(name=name, score=math.prod(1 / r for r in ratios) ** (1 / len(ratios)),
                       positive_in_all_audits=all(r < 1 for r in ratios), audits=audits))
eligible = [s for s in scores if s['positive_in_all_audits']]
selected = max(eligible, key=lambda s: s['score'])['name'] if eligible else baseline
result = dict(selected=selected, baseline=baseline, operator_only=True,
              fixed_splits={'B1': 5, 'B8': 8}, candidates=scores,
              selection_rule='Positive at both fixed workloads in all three audits; maximum geometric speedup')
(root / 'selection.json').write_text(json.dumps(result, indent=2) + '\n')
(root / 'selected-preset.txt').write_text(selected + '\n')
lines = []
for name in ('libpspkv-mixed-cube.so', 'libpspkv-mixed-cube-previous.so'):
    path = Path('/assets') / name
    lines.append(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + str(path) + '\n')
(root / 'selected-libraries-container.sha256').write_text(''.join(lines))
print(json.dumps(result, indent=2), flush=True)
