# Packed-fp4 vendor manifest

Changed sources for the packed-fp4 variable-stride K layout. The md5s below
were recorded on the local tree; the remote eco4 tree must carry the matching
checksums after each deploy (verify with `md5sum` after any scp).

| File | Role |
| --- | --- |
| `vllm/v1/worker/psp_kv_state.py` | `pack_fp4` gate, `k_row_offsets`, interleaved `block_offsets`, in-place `_refresh_packed_row_offsets`, `_layer_slice` consumers |
| `vllm/v1/attention/backends/psp_kv_attn.py` | slices the per-layer `block_offsets` row on the decode path (K/V offsets both go through it), passes the sliced `k_row_offsets`, `PSPKV_ATTN_DUMP` verification hook |
| `vllm/v1/attention/backend.py` | `CommonAttentionMetadata.k_row_offsets` |
| `vllm/envs.py` | `PSPKV_PACK_FP4` |
| `csrc/attention/psp_kv/common/quantize_and_scatter_kernel.cu` | packed scatter + single-token writes |
| `csrc/attention/psp_kv/enhanced/paged_attention_enhanced.cu` | packed fp8pv staging/dequant (separate `skp` buffer: mixed fixed-mode rows no longer clobber row 0 in place), per-group K scale fold on every mixed row |
| `csrc/attention/psp_kv/basic/dequant_kernel.cu` | packed prefix-dequant addressing |
| `csrc/attention/psp_kv_wrapper.cu` | nullable `k_row_offsets` on the four ops |
| `tests/kernels/attention/test_psp_kv_kernels.py` | packed scatter/writeback/decode tests, fixed-mode row-0 and all-fp8 per-group-scale kernel regressions |
| `tests/v1/attention/test_psp_kv_backend_cpu.py` | decode-path per-layer `block_offsets` regression |
| `scripts/pydeq.py`, `scripts/pyexp.py` | Python reference dequant (verification tooling) |
| `scripts/pyref.py`, `scripts/pydiff.py`, `scripts/pyrepro.py` | engine cache dump + dequant, kernel-variant and offline kernel repro harnesses |
| `scripts/verify_fix.sh` | end-to-end post-fix verification (tests, repro, engine token compare) |
| `scripts/xproc_loader.py` | packed-aware byte-check indexing |
| `docs/PSP_KV_FORMAT_CONTRACT.md` | packed-fp4 section |

## Checksums (local tree)

Recorded with `md5sum` on the working tree; the deployed eco4 tree must match.

| File | md5 |
| --- | --- |
| `vllm/v1/worker/psp_kv_state.py` | `65eefd77fc5a11043b0a72a2fe8125c5` |
| `vllm/v1/attention/backends/psp_kv_attn.py` | `b1de622e66bc37dbe2bb9ff365181991` |
| `vllm/v1/attention/backend.py` | `3b9f70c35557df67434f95e854b37715` |
| `vllm/envs.py` | `e33b7959441f8218d825acf31d475f42` |
| `csrc/attention/psp_kv/common/quantize_and_scatter_kernel.cu` | `cddcd7faabb27ad184b4082269cf34f4` |
| `csrc/attention/psp_kv/enhanced/paged_attention_enhanced.cu` | `23cea7f4a55532ffe349f99534f2a4b7` |
| `csrc/attention/psp_kv/basic/dequant_kernel.cu` | `4057a9b7e011e4e58dc73d53504f149f` |
| `csrc/attention/psp_kv_wrapper.cu` | `9acdc9a4233ee0412fbdf435744bcccb` |
| `tests/kernels/attention/test_psp_kv_kernels.py` | `8863a4576a0953c43e2ad76eb52d2297` |
| `tests/v1/attention/test_psp_kv_backend_cpu.py` | `1e7cdf7709c65cbd02689def03f2ccb9` |
| `scripts/pyref.py` | `12fb890ffae314930e06c0f605dfa752` |
| `scripts/pydiff.py` | `1103ac37347aac77b568935c5c4fa3ce` |
| `scripts/pyrepro.py` | `6e86fd0bfc37ea252fdd8a7689b77933` |
| `scripts/verify_fix.sh` | `f75f648a2b4b4773b39b9c7be5beef7a` |
| `scripts/xproc_loader.py` | `826ebc1bfe80687cf486b1368456cc36` |
