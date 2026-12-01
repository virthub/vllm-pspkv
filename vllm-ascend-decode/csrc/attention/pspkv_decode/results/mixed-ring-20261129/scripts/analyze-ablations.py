"""Keep each screen and repeated fixed-workload audit in its own scope."""

import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('root', type=Path)
args = parser.parse_args()
rows = []
prefix = 'selected_int8_pair_qk_pv_'
for revision in ('screen-r1', 'screen-r2', 'screen-r3', 'audit-forward', 'audit-reverse'):
    for batch in (1, 8):
        data = json.loads((args.root / f'{revision}-b{batch}.json').read_text())
        c = data['records'][0]
        assert (c['batch'], c['input_tokens'], c['splits']) == (batch, 32768, 5 if batch == 1 else 8)
        base = c['ms'][prefix + 'group4_command']
        for name, value in c['ms'].items():
            if name.startswith(prefix):
                rows.append(dict(revision=revision, batch=batch, preset=name.removeprefix(prefix),
                                 baseline_ms=base, ms=value, time_reduction_pct=100 * (1 - value / base),
                                 card=7, split=c['splits']))
(args.root / 'ablations.json').write_text(json.dumps(rows, indent=2) + '\n')
print('Verified fixed-split ablations:', len(rows))
