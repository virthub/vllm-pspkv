import os, sys
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PSPKV_FORMAT", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_PRECISION", "1")
os.environ.setdefault("PSPKV_ADAPTIVE_E", "0.01")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
packed = os.environ.get("PACK", "0") == "1"
if packed:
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
# find the first (layer, block, head) row with an fp4 group
found = None
for li in range(state.k_fmt_table.shape[0]):
    fp4mask = state.k_fmt_table[li] == 3
    nz = fp4mask.nonzero()
    if nz.numel():
        b, kv, g = nz[0].tolist()
        found = (li, b, kv, g)
        break
if found is None:
    print("NO_FP4_ROWS", flush=True)
    raise SystemExit(0)
li, block_id, kv, g0 = found
kc = state.layer_caches[li][1].flatten()
kft = state.k_fmt_table[li]
sc = state.scale_table[li]
groups = kft[block_id, kv].cpu().tolist()
if packed:
    ro = state.k_row_offsets[li, block_id].cpu().tolist()
    row_len = ro[kv + 1] - ro[kv]
    k_base = int(state.block_offsets[li, 0, block_id].item()) + ro[kv]
else:
    row_len = 128
    # token-major: the head's row at the block + (token * kv_heads + h) * row_bytes
    k_base = int(state.block_offsets[block_id].item()) + kv * 128
vals = []
goff = 0
for g, f in enumerate(groups):
    gscale = float(sc[block_id, kv, g].item())
    for i in range(16):
        if f == 3:
            if packed:
                b = int(kc[k_base + goff + i // 2].item())
                nib = (b >> (4 * (i & 1))) & 0xF
            else:
                nib = int(kc[k_base + goff + i].item()) & 0xF
            v = (nib & 0x7) * 0.5
            vals.append(v * gscale)
        else:
            b = int(kc[k_base + goff + i].item())
            vals.append(float(b) / 127.0 * gscale)
    goff += (8 if f == 3 else 16) if packed else 16
print("FOUND:", (li, block_id, kv, g0), flush=True)
print("GROUPS:", groups, flush=True)
print("ROW_LEN:", row_len, "K_BASE:", k_base, flush=True)
print("FIRST32:", [f"{v:.3f}" for v in vals[:32]], flush=True)
print("SUM128:", f"{sum(vals):.3f}", flush=True)
# FULL-row scan: every row of blocks 0-1, the dequantized sum per row.
full = []
for li2 in range(state.k_fmt_table.shape[0]):
    kc2 = state.layer_caches[li2][1].flatten()
    sc2 = state.scale_table[li2]
    row_sums = []
    for b2 in range(2):
        for kv2 in range(8):
            groups2 = state.k_fmt_table[li2][b2, kv2].cpu().tolist()
            if packed:
                ro2 = state.k_row_offsets[li2, b2].cpu().tolist()
                kb2 = int(state.block_offsets[li2, 0, b2].item()) + ro2[kv2]
            else:
                kb2 = int(state.block_offsets[b2].item()) + kv2 * 128
            s2 = 0.0
            goff2 = 0
            for g2, f2 in enumerate(groups2):
                gs2 = float(sc2[b2, kv2, g2].item())
                for i2 in range(16):
                    if f2 == 3:
                        if packed:
                            bb2 = int(kc2[kb2 + goff2 + i2 // 2].item())
                            nib2 = (bb2 >> (4 * (i2 & 1))) & 0xF
                        else:
                            nib2 = int(kc2[kb2 + goff2 + i2].item()) & 0xF
                        s2 += (nib2 & 0x7) * 0.5 * gs2
                    else:
                        s2 += float(kc2[kb2 + goff2 + i2].item()) / 127.0 * gs2
                goff2 += (8 if f2 == 3 else 16) if packed else 16
            row_sums.append(round(s2, 3))
    full.append(row_sums)
print("FULL_ROWS:", full, flush=True)
# cross-layer scan: the first mixed row of every layer, the sum only
sums = []
for li2 in range(state.k_fmt_table.shape[0]):
    nz = (state.k_fmt_table[li2] == 3).nonzero()
    if not nz.numel():
        sums.append(-1.0)
        continue
    # sum over EVERY mixed row of this layer (the rows with any fp4 group)
    seen = set()
    layer_sum = 0.0
    for (b2, kv2, _) in nz.cpu().tolist():
        if (b2, kv2) in seen:
            continue
        seen.add((b2, kv2))
        groups2 = state.k_fmt_table[li2][b2, kv2].cpu().tolist()
        kc2 = state.layer_caches[li2][1].flatten()
        sc2 = state.scale_table[li2]
        if packed:
            ro2 = state.k_row_offsets[li2, b2].cpu().tolist()
            kb2 = int(state.block_offsets[li2, 0, b2].item()) + ro2[kv2]
        else:
            kb2 = int(state.block_offsets[b2].item()) + kv2 * 128
        goff2 = 0
        for g2, f2 in enumerate(groups2):
            gs2 = float(sc2[b2, kv2, g2].item())
            for i2 in range(16):
                if f2 == 3:
                    if packed:
                        bb2 = int(kc2[kb2 + goff2 + i2 // 2].item())
                        nib2 = (bb2 >> (4 * (i2 & 1))) & 0xF
                    else:
                        nib2 = int(kc2[kb2 + goff2 + i2].item()) & 0xF
                    layer_sum += (nib2 & 0x7) * 0.5 * gs2
                else:
                    layer_sum += float(kc2[kb2 + goff2 + i2].item()) / 127.0 * gs2
            goff2 += (8 if f2 == 3 else 16) if packed else 16
    sums.append(round(layer_sum, 3))
print("LAYER_SUMS:", sums, flush=True)
print("TOKENS:", o[0].outputs[0].token_ids, flush=True)
