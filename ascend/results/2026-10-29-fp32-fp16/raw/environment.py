import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

root = Path('/run32')
versions = {}
for distribution in ('torch', 'torch-npu', 'transformers', 'vllm', 'vllm-ascend'):
    try:
        versions[distribution] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        versions[distribution] = None
binaries = {}
for name in ('libfp32vector-v8.so', 'libfp32cube-v1.so', 'libfp32cube-v2.so', 'libfp32cube-v3.so', 'libfp32cube-v4.so', 'libfp32writer.so'):
    p = root / name
    binaries[name] = hashlib.sha256(p.read_bytes()).hexdigest()
report = {
    'python': sys.version, 'machine': platform.machine(), 'packages': versions,
    'torch_cxx11_abi': bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    'sdk_environment': os.environ.get('ASCEND_HOME_PATH'),
    'sdk_resolved': str(Path('/usr/local/Ascend/ascend-toolkit/latest').resolve()),
    'compiler': subprocess.run(['bisheng', '--version'], text=True, capture_output=True, check=True).stdout,
    'binary_sha256': binaries,
}
(root / 'environment.json').write_text(json.dumps(report, indent=2))
