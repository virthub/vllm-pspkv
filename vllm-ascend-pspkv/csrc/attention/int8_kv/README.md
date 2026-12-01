# INT8 KV decode kernel (design + integration point)

Status: **design/prototype only**.  The Python patch path uses the vendor
`npu_fused_infer_attention_score` antiquant kernel.  Measured on 910B3,
batch=1/512, that kernel is ~6 ms/token slower than native FP16 FIA, so the
only way to beat native is a fused decode kernel that removes the separate
antiquant + attention launches.

## Target kernel

Inputs (per decode step, per layer, per rank):

- `q`        : `[B, H_q, 1, D]` fp16
- `k_int8`   : paged `[num_blocks, block_size, H_kv, D]` int8
- `v_int8`   : paged `[num_blocks, block_size, H_kv, D]` int8
- `k_scale`  : `[1, H_kv, 1, D]` fp16 (per-channel, BNSD)
- `k_offset` : same shape, fp16
- `v_scale`  : same shape, fp16
- `v_offset` : same shape, fp16
- `block_table`, `seq_lens`

Output: `[B, H_q, 1, D]` fp16.

Algorithm: one CTA per `(batch, q_head)`; stream K/V pages through UB,
dequantize tiles to fp16 in UB, run QK^T -> online softmax -> PV without
writing dequantized KV back to GM.  Keep `k_scale/k_offset` in UB across the
sequence.  For GQA, loop KV heads per q-head group and reuse the K tile.

Expected win vs C8 FIA: one kernel instead of FIA's internal antiquant pass +
attention pass; no FP16 KV materialization in GM; no extra `WriteDecode`
launch.  Expected break-even is long context / large batch, not batch1/512.

## Integration

1. implement `int8_kv_decode_kernel.cpp` with Ascend C, register it as a
   custom op in `vllm_ascend/ops/int8_kv.py`;
2. dispatch from `AscendInt8KVAttentionBackendImpl.forward` when
   `decode_only` and `VLLM_ASCEND_INT8_KV_KERNEL=1`;
3. keep the FIA path as fallback.

The file here is a scaffold: it must be built with the same `ccec` toolchain /
CMake flow as the other kernels in `csrc/attention/`, which is not wired yet.
