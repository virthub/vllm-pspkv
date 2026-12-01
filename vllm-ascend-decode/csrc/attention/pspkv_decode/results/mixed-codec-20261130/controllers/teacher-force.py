"""Pinned vLLM quality adapter: select fixed tokens after computing untouched logprobs.

This process-local adapter changes no installed files. It restores both hooks
on exit. Its timings are ineligible for performance comparisons.
"""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--targets-file', type=Path, required=True)
own, remaining = parser.parse_known_args()
reference = json.loads(own.targets_file.read_text())
targets = reference['records'][0]['tokens'][0]
assert len(targets) == 192
output = Path(remaining[remaining.index('--output') + 1])
assert remaining[remaining.index('--batch') + 1] == '1'
sys.path.insert(0, '/plugin/benchmarks')
benchmark = importlib.import_module('bench_pspkv_mixed_cube_vllm')
from vllm.v1.engine.llm_engine import LLMEngine
from vllm_ascend.sample.sampler import AscendSampler

original_add = LLMEngine.add_request
original_greedy = AscendSampler.greedy_sample
state = dict(active=None, requests={})


def add_request(self, request_id, *args, **kwargs):
    if state['active'] is not None:
        assert len(state['requests'][state['active']]) == len(targets)
    assert str(request_id) not in state['requests']
    state['active'] = str(request_id)
    state['requests'][state['active']] = []
    return original_add(self, request_id, *args, **kwargs)


def greedy(logits):
    if state['active'] is None:
        return original_greedy(logits)
    assert logits.shape[0] == 1
    records = state['requests'][state['active']]
    assert len(records) < len(targets)
    target = targets[len(records)]
    # Verify the reported NLL against a second calculation on the original
    # logits. Token selection never masks, biases, or mutates these logits.
    nll = float((-logits.float().log_softmax(dim=-1)[0, target]).cpu())
    argmax = int(logits.argmax(dim=-1)[0].cpu())
    records.append(dict(target=target, original_nll=nll, original_argmax=argmax))
    return torch.full((1,), target, dtype=torch.int64, device=logits.device)


LLMEngine.add_request = add_request
AscendSampler.greedy_sample = staticmethod(greedy)
sys.argv = [sys.argv[0], *remaining]
try:
    benchmark.main()
finally:
    LLMEngine.add_request = original_add
    AscendSampler.greedy_sample = staticmethod(original_greedy)

data = json.loads(output.read_text())
assert data['prompt_sha256'] == reference['prompt_sha256']
assert data['input_tokens'] == reference['input_tokens']
assert data['output_tokens'] == len(targets) and data['decode_logprobs']
assert data['validation']['eligible_for_speedup']
for record in data['records']:
    assert record['tokens'] == [targets]
    observed = state['requests'][f'mixed-cube-{record["round"]}-0']
    assert len(observed) == len(targets)
    nll = record['decode_nll'][0]['token_nll']
    assert max(abs(a-b['original_nll']) for a,b in zip(nll, observed, strict=True)) <= 1e-6
data['runtime_admission'] = data['validation']
data['validation'] = dict(eligible_for_speedup=False, issues=['Teacher-forced quality-only run; timings are not performance evidence'])
data['teacher_force'] = dict(verified=True, targets_file_sha256=hashlib.sha256(own.targets_file.read_bytes()).hexdigest(),
                             canonical_variant=reference['variant'], canonical_targets=targets,
                             logits_unmodified=True, original_nll_independently_checked=True,
                             max_mean_nll_regression=1e-3, max_token_nll_regression=2e-2,
                             requests=state['requests'])
output.write_text(json.dumps(data, indent=2)+'\n')
print('TEACHER_FORCE_VERIFIED', len(data['records']), len(targets), flush=True)
