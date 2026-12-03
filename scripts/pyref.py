import ast
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("PSPKV_ATTN_DUMP", "1")
packed = os.environ.get("PACK", "0") == "1"
if packed:
    os.environ["PSPKV_PACK_FP4"] = "1"
sys.path.insert(0, "/root/workspace/vllm-pspkv")
import torch
from vllm import LLM, SamplingParams


def e4m3(b):
    if b == 0:
        return 0.0
    sign = -1.0 if b & 0x80 else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0:
        return sign * (m / 8.0) * (2.0 ** -6)
    return sign * (1.0 + m / 8.0) * (2.0 ** (e - 7))


def fp4(nib):
    """Sign-magnitude int4: magnitude 0..7 in the low 3 bits, sign in bit 3."""
    mag = nib & 0x7
    return -mag if (nib & 0x8) else mag


llm = LLM(model="Qwen/Qwen3-0.6B", attention_backend="PSP_KV", block_size=128,
          enforce_eager=True, max_model_len=512, gpu_memory_utilization=0.6,
          dtype="float16", enable_prefix_caching=False)
tok = llm.get_tokenizer()
ids = tok(("The history of the printing press begins in the fifteenth century. "
           "Johannes Gutenberg, a goldsmith from Mainz, developed movable type "
           "around the year 1440.") * 6, add_special_tokens=False)["input_ids"]
MAXTOK = int(os.environ.get("MAXTOK", "8"))
o = llm.generate([ids], SamplingParams(max_tokens=MAXTOK, temperature=0,
                                       ignore_eos=True), use_tqdm=False)
print("TOKENS:", o[0].outputs[0].token_ids, flush=True)

state = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.psp_kv_state
num_kv = 8
num_blocks = 3288
num_layers = state.num_layers

# Parse the first REAL decode step's layer-0 dump: the physical block table
# and the context length the kernel actually attended over. Early log lines
# come from a ctx<=128 warmup pass over uninitialized cache; skip them.
log = sys.argv[1]
bt, ctx = None, None
for line in open(log):
    m = re.search(r"layer=0 bt=(\[\[.*?\]\]) ctx=(\d+)", line)
    if m:
        c = int(m.group(2))
        if c > 128:
            bt = ast.literal_eval(m.group(1))[0]
            ctx = c
            break
assert bt is not None and ctx is not None, "layer=0 bt/ctx line not found"
num_prompt = ctx - 1
print("BLOCKS:", bt, "CTX:", ctx, "NPROMPT:", num_prompt, flush=True)

# Per-layer fp4-group census of the context's physical blocks.
ctx_blocks = set(bt[: (num_prompt + 127) // 128])
fp4_counts = {}
for li in range(num_layers):
    kft_li = state.k_fmt_table[li].cpu()
    cnt = 0
    for pb in ctx_blocks:
        cnt += int((kft_li[pb] == 3).sum().item())
    fp4_counts[li] = cnt
print("FP4_GROUPS_PER_LAYER:", {k: v for k, v in fp4_counts.items() if v},
      flush=True)

# Dequantize every (token, kv_head) K/V row of the prompt PLUS the decode
# slots (tokens ctx-1 .. ctx+6) for EVERY layer.
K_all, V_all = {}, {}
kft_0 = state.k_fmt_table[0].cpu()
sc_0 = state.scale_table[0].cpu()
num_rows = num_prompt + MAXTOK
for li in range(num_layers):
    kc = state.layer_caches[li][1].flatten()
    kft = state.k_fmt_table[li].cpu()
    sc = state.scale_table[li].cpu()
    K = torch.zeros(num_rows, num_kv, 128, dtype=torch.float32)
    V = torch.zeros(num_rows, num_kv, 128, dtype=torch.float32)
    for t in range(num_rows):
        pb = bt[t // 128]
        tok_in_block = t % 128
        for kv2 in range(num_kv):
            groups2 = kft[pb, kv2].tolist()
            if packed:
                ro2 = state.k_row_offsets[li, pb].cpu().tolist()
                k_base = (int(state.block_offsets[li, 0, pb].item())
                          + tok_in_block * ro2[8] + ro2[kv2])
                v_base = (int(state.block_offsets[li, 1, pb].item())
                          + (tok_in_block * num_kv + kv2) * 64)
            else:
                k_base = (int(state.block_offsets[pb].item())
                          + (tok_in_block * num_kv + kv2) * 128)
                v_base = (int(state.block_offsets[num_blocks + pb].item())
                          + (tok_in_block * num_kv + kv2) * 64)
            goff = 0
            for g2, f2 in enumerate(groups2):
                gs2 = float(sc[pb, kv2, g2].item())
                for i2 in range(16):
                    if f2 == 3:
                        if packed:
                            bb2 = int(kc[k_base + goff + i2 // 2].item())
                            nib2 = (bb2 >> (4 * (i2 & 1))) & 0xF
                        else:
                            nib2 = int(kc[k_base + goff + i2].item()) & 0xF
                        K[t, kv2, g2 * 16 + i2] = fp4(nib2) * gs2
                    else:
                        K[t, kv2, g2 * 16 + i2] = (
                            e4m3(int(kc[k_base + goff + i2].item())) * gs2)
                goff += (8 if f2 == 3 else 16) if packed else 16
            for d in range(128):
                byte = int(kc[v_base + d // 2].item())
                nib = (byte >> (4 * (d & 1))) & 0xF
                vscale = float(sc[num_blocks + pb, kv2, d // 16].item())
                V[t, kv2, d] = fp4(nib) * vscale
    K_all[li] = K
    V_all[li] = V
print("REF_DEQUANT_OK", flush=True)
print("K_SUM:", f"{K_all[0].sum().item():.3f}", "V_SUM:",
      f"{V_all[0].sum().item():.3f}", flush=True)
kft_all, sc_all, roffs_all = {}, {}, {}
for li in range(num_layers):
    kft_all[li] = state.k_fmt_table[li].cpu()
    sc_all[li] = state.scale_table[li].cpu()
    if packed:
        roffs_all[li] = state.k_row_offsets[li].cpu()
torch.save(
    {
        "K": K_all[0], "V": V_all[0], "K_all": K_all, "V_all": V_all,
        "kft": kft_0, "sc": sc_0, "num_blocks": num_blocks,
        "kft_all": kft_all, "sc_all": sc_all, "roffs_all": roffs_all,
        "bt": bt, "ctx": ctx, "fp4_counts": fp4_counts,
    },
    f"/tmp/ref_l0_{'packed' if packed else 'unpacked'}.pt",
)
