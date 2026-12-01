"""Verify the complete run and assemble an auditable local delivery."""

import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

base = Path(__file__).resolve().parent
project = base.parent / 'vllm-ascend-decode'
decode = project / 'csrc/attention/pspkv_decode'
result = decode / 'results/mixed-ring-20261129'
work = base / 'delivery-work'
assert not result.exists(), result
work.mkdir(exist_ok=True)
with tarfile.open(base / 'delivery-raw.tar.gz') as archive:
    archive.extractall(work, filter='data')
manifest = json.loads((base / 'source-r3-sha256.json').read_text())
assert manifest == json.loads((work / 'source-sha256.json').read_text())
assert len(manifest) == 44
for name, expected in manifest.items():
    assert hashlib.sha256((project / name).read_bytes()).hexdigest() == expected, name
with tarfile.open(base / 'source-r3-final.tar.gz') as archive:
    members = [m for m in archive.getmembers() if m.isfile()]
    assert len(members) == 44
    assert all(hashlib.sha256(archive.extractfile(m).read()).hexdigest() == manifest[m.name] for m in members)
shutil.copy2(base / 'source-r3-final.tar.gz', work / 'source-final.tar.gz')
for name in ('changes.patch', 'changed-sources.json'):
    shutil.copy2(base / name, work / name)
for path in base.glob('value-probe*-sha256.json'):
    shutil.copy2(path, work / 'source-archives' / path.name)
archive_checks = []
for archive_name, manifest_name in (
    ('before-source.tar.gz', 'before-sha256.json'),
    ('source-r1-final.tar.gz', 'source-r1-sha256.json'),
    ('source-r2-final.tar.gz', 'source-r2-sha256.json'),
    ('source-r3-final.tar.gz', None),
    ('value-probe-source.tar.gz', 'value-probe-sha256.json'),
    ('value-probe-r3-source.tar.gz', 'value-probe-r3-sha256.json'),
    ('value-probe-r3b-source.tar.gz', 'value-probe-r3b-sha256.json'),
):
    expected = json.loads((base / manifest_name).read_text()) if manifest_name else manifest
    with tarfile.open(work / 'source-archives' / archive_name) as archive:
        files = [m for m in archive.getmembers() if m.isfile()]
        assert {m.name for m in files} == set(expected), archive_name
        assert all(hashlib.sha256(archive.extractfile(m).read()).hexdigest() == expected[m.name] for m in files), archive_name
    archive_checks.append(dict(archive=archive_name, files=len(files), verified=True))
(work / 'diagnostics/source-archive-verification.json').write_text(json.dumps(archive_checks, indent=2) + '\n')
(work / 'inputs').mkdir(exist_ok=True)
shutil.copy2(base.parent / '.tmp_mixed_pbridge_20261129/sonnet.txt', work / 'inputs/sonnet.txt')
for path in base.glob('cpu-*.log'):
    shutil.copy2(path, work / 'diagnostics' / path.name)
shutil.copy2(base / 'cpu-commands.txt', work / 'diagnostics/cpu-commands.txt')
for name in ('analyze.py', 'analyze-validation.py', 'analyze-ablations.py', 'audit-model-metadata.py',
             'render-report.py', 'finalize-local.py', 'select-final.py'):
    shutil.copy2(base / name, work / 'scripts' / name)


def run(script, arguments, log):
    completed = subprocess.run([sys.executable, str(base / script), *map(str, arguments)],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (work / log).write_text(completed.stdout)
    print(completed.stdout)
    completed.check_returncode()


run('analyze-validation.py', [work / 'diagnostics'], 'diagnostics/validation-analysis.log')
run('analyze-ablations.py', [work / 'diagnostics'], 'diagnostics/ablation-analysis.log')
for folder in ('main', 'quality'):
    run('audit-model-metadata.py', [work / folder, '--manifest', work / 'source-sha256.json'],
        folder + '/metadata-audit.log')
run('analyze.py', [work / 'main', '--quality-root', work / 'quality'], 'main/final-analysis.log')
summary = json.loads((work / 'main/summary.json').read_text())
assert len(summary['models']) == len(summary['inverse']) == 2
assert len(summary['quality']) == 3 and len(summary['profile']) == 14
assert all(r['samples'] == 3 for r in summary['profile'])
environment = json.loads((work / 'diagnostics/environment-final.json').read_text())
assert len(environment['source_sha256']) == 35
assert all(manifest[name] == value for name, value in environment['source_sha256'].items())
source_check = (work / 'diagnostics/final-source-verification.txt').read_text().splitlines()
assert len(source_check) == 44 and all(line.endswith(': OK') for line in source_check)
for folder, name in (('diagnostics', 'final'), ('diagnostics', 'validation-final'),
                     ('diagnostics', 'selection-final'), ('diagnostics', 'screen-r3'),
                     ('main', 'model-final'), ('quality', 'quality'), ('diagnostics', 'profile')):
    assert (work / folder / f'{name}-exit-code').read_text().strip() == '0', (folder, name)
assert (work / 'quality/quality-card.txt').read_text().strip() == '6'
report = decode / 'MIXED_RING_REPORT_20261129.zh-CN.md'
run('render-report.py', [work, report], 'diagnostics/report-generation.log')
(work / 'documentation').mkdir(exist_ok=True)
for name in ('README.zh-CN.md', 'MIXED_RING_20261129.zh-CN.md', 'MIXED_RING_REPORT_20261129.zh-CN.md'):
    shutil.copy2(decode / name, work / 'documentation' / name)
delivery = dict(status='validated', selected='group4_exchange_banks_events_value', flags=46898278303,
                fixed_splits={'B1_32K': 5, 'B8_32K': 8}, split_scan=False,
                source_files=44, main_model_configurations=8, inverse_configurations=6,
                quality_configurations=9, quality_rounds=2, quality_output_tokens=192,
                cpu_tests=29, main_npu_checks=8000, bitwise_cases=3420, mutation_cases=228,
                prefix_cases=1596, cpu_int32_primitive_cases=76, unsupported_gqa1_probe_failures=4,
                library_sha256=environment['library_sha256'])
(work / 'delivery.json').write_text(json.dumps(delivery, indent=2) + '\n')
(work / 'README.zh-CN.md').write_text('''# 本轮可复核结果

本轮从 `group4_command` 对照独立 INT8 缓冲、V loader 与 QK exchange，
固定 B1/32K split=5、B8/32K split=8，没有扫描 split 或放宽精度预算。
实测结论见 [完整报告](../../MIXED_RING_REPORT_20261129.zh-CN.md)。

- `main/summary.json`：完整模型主矩阵、逆序、生成回归及 eager profiler。
- `diagnostics/selection.json`：筛选、正序和逆序算子审计及选择依据。
- `diagnostics/ablations.json`：各轮结果分开保存，包含未胜出的组合。
- `diagnostics/validation-summary.json`：数值、Graph 重放、边界与 CPU INT32 primitive 对照。
- `quality/`：三类任务、三个版本各两轮、192 输出与逐 token NLL；仅证明本轮保持旧版行为。
- `source-final.tar.gz`、`source-sha256.json`：44 文件最终源码及哈希。
- `changes.patch`、`changed-sources.json`：相对本轮开始前源码的完整差异。
- `source-archives/`：旧版 42 文件、各轮及 primitive 诊断快照，含失败的 GQA=1 exchange 实验。
- `diagnostics/source-archive-verification.json`：七份快照与各自 manifest 的校验结果。
- `scripts/`：运行控制与独立证据分析脚本；`inputs/sonnet.txt` 保存自然文本输入。

新 QK strided export 仅用于 GQA=2；GQA=1 使用原写回方式。
没有将失败的实验计为验证通过。所有交付文件由 `SHA256SUMS` 校验。
''')
paths = sorted(p for p in work.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
(work / 'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + str(p.relative_to(work)) + '\n' for p in paths))
shutil.move(work, result)
with tarfile.open(base / 'delivery-final.tar.gz', 'w:gz') as archive:
    archive.add(result, arcname='.')
digest = hashlib.sha256((base / 'delivery-final.tar.gz').read_bytes()).hexdigest()
(base / 'delivery-final.sha256').write_text(digest + '  delivery-final.tar.gz\n')
print(f'Verified {len(paths)} delivered files; archive SHA256 {digest}')
