"""End-to-end virthub generation with the real Rust connector + daemon."""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")

sys.path.insert(0, "/root/workspace/vllm-pspkv")

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.config.kv_transfer import KVTransferConfig  # noqa: E402

llm = LLM(
    model="Qwen/Qwen3-0.6B",
    attention_backend="PSP_KV",
    block_size=128,
    enforce_eager=True,
    max_model_len=256,
    gpu_memory_utilization=0.5,
    dtype="float16",
    kv_transfer_config=KVTransferConfig(kv_connector="virthub", kv_role="kv_both"),
    enable_prefix_caching=False,
)
print("ENGINE_UP", flush=True)
outs = llm.generate(
    ["The capital of France is", "Machine learning is"],
    SamplingParams(max_tokens=16, temperature=0, ignore_eos=True),
    use_tqdm=False,
)
for o in outs:
    print("OUT:", o.outputs[0].text.strip()[:80], flush=True)
# Second generation: the first batch's finished blocks ride the next
# prefill as the save plan.
outs2 = llm.generate(
    ["The theory of relativity"],
    SamplingParams(max_tokens=8, temperature=0, ignore_eos=True),
    use_tqdm=False,
)
for o in outs2:
    print("OUT2:", o.outputs[0].text.strip()[:60], flush=True)
print("GENERATE_OK", flush=True)
