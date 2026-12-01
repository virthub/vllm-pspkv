import hashlib
import json
from pathlib import Path

manifest = json.loads(Path('/tmp/source-manifest.json').read_text())
actual = {name: hashlib.sha256((Path('/plugin') / name).read_bytes()).hexdigest() for name in manifest}
assert actual == manifest, {name: (expected, actual[name]) for name, expected in manifest.items() if actual[name] != expected}
print(f'All {len(manifest)} source files match the local final manifest.')
