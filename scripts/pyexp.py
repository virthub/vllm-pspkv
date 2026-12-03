import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ["PSPKV_PACK_FP4"] = "1"
sys.path.insert(0, "/root/workspace/vllm-pspkv")
import torch
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-0.6B", attention_backend="PSP_KV", block_size=128,
          enforce_eager=True, max_model_len=512, gpu_memory_utilization=0.6,
          dtype="float16", enable_prefix_caching=False)
tok = llm.get_tokenizer()
ids = tok(("The history of the printing press begins in the fifteenth century. "
           "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
           "around the year 1440.") * 6, add_special_tokens=False)["input_ids"]
o = llm.generate([ids], SamplingParams(max_tokens=8, temperature=0,
                                       ignore_eos=True), use_tqdm=False)
state = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.psp_kv_state

# e4m3 decode mirror of the kernel's hardware conversion
def e4m3(v):
    if v == 0:
        return 0.0
    e = (v >> 3) & 0xF
    m = v & 0x7
    return (1.0 + m / 8.0) * (2.0 ** (e - 7)) if e else 0.0

li = 0
kc = state.layer_caches[li][1].flatten()
print("RO_B1:", state.k_row_offsets[li, 1].cpu().tolist(), flush=True)
print("KFMT_B1_H5:", state.k_fmt_table[li, 1, 5].cpu().tolist(), flush=True)
print("KFMT_B1_H0:", state.k_fmt_table[li, 1, 0].cpu().tolist(), flush=True)
ro = state.k_row_offsets[li].cpu()
kft = state.k_fmt_table[li].cpu()
sc = state.scale_table[li].cpu()
bo = state.block_offsets[li].cpu()
for b in range(2):
    for h in range(8):
        groups = kft[b, h].tolist()
        if 3 not in groups:
            continue
        rb = ro[b, h + 1].item() - ro[b, h].item()
        k_base = int(bo[0, b].item()) + int(ro[b, h].item())
        skp = [int(kc[k_base + i].item()) for i in range(4)]
        # the kernel prints the PRE-fold dequantized halves (the raw e4m3)
        sk = [round(e4m3(v), 3) for v in skp]
        print(
            f"[pyexp] pb={b} h={h} tok=0 "
            f"skp={''.join(f'{v:02x}' for v in skp)} "
            f"sk0={sk[0]} sk1={sk[1]} sk2={sk[2]} sk3={sk[3]} "
            f"sc0={float(sc[b, h, 0].item()):.4f} sc1={float(sc[b, h, 1].item()):.4f}",
            flush=True,
        )
print("TOKENS:", o[0].outputs[0].token_ids, flush=True)
