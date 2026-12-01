# PSP-KV: Precision-Scalable Paged KV Caching for LLM Serving across GPUs and NPUs

> Working manuscript skeleton, November 14, 2026. This is a research and writing draft, not a submission-ready paper. Proposed mechanisms are distinguished from implemented components. All final evaluation results are pending. Legacy A100, L40, and RTX 4090 experiments are excluded under the current [evidence policy](EVIDENCE_POLICY.zh-CN.md). Planned evaluation platforms are RTX 5090 and Ascend.

## Abstract — provisional, without performance claims

Low-precision key–value caching reduces the representation size of transformer state, but a smaller representation alone does not establish a faster or more memory-efficient serving system. Precision decisions interact with mutable cache pages, quantization metadata, physical allocation, and the hardware path used to consume compressed state. We investigate PSP-KV, a paged caching design that makes precision an explicitly managed page property. The design combines a joint key–value reconstruction criterion, separate scaling of keys and values, page-lifecycle rules, and backend-specific attention implementations. Its CUDA and Ascend components explore how a shared logical interface can accommodate different representations and execution paths. The current Ascend prototype supports page-head-level FP16/INT8 selection and direct mixed-page attention; full online capacity management and a common cross-platform policy remain work in progress. Our planned evaluation separates codec effects from kernel and scheduling effects and measures model quality, actual memory use, and service-level performance under matched configurations. **[Replace this final sentence with measured findings only after the evaluation is complete.]**

## 1. Introduction

Autoregressive language-model serving retains attention keys and values to avoid recomputing previous tokens. This state grows with the total number of cached tokens, including both prompt and generated tokens, and competes with weights and execution workspaces for device memory. Long contexts and concurrent requests therefore make KV-cache management a systems problem as well as a numerical-representation problem.

Quantization addresses the representation cost by storing KV entries with fewer bits. Existing work has already established asymmetric treatment of keys and values, mixed-precision allocation, and compressed attention kernels. The question for this paper is consequently not whether low-bit KV representations are possible. It is how a runtime can use such representations while accounting for their quality, allocation, and execution consequences together.

Three interactions motivate the design. First, a growing page does not have stable statistics: a scale estimated before the page is complete may no longer describe its contents. Second, encoding a page in fewer bytes does not release capacity if the allocator continues to reserve its original high-precision span. Third, a representation that is efficient on one accelerator can incur conversion, layout, or synchronization costs on another. These interactions make a global cache-dtype switch an incomplete control interface.

PSP-KV investigates a page-oriented control boundary. A policy evaluates candidate representations, a page-management layer tracks the physical state and its metadata, and a device-specific attention implementation consumes the selected representation. The intended separation allows the logical cache interface to remain explicit while each backend uses supported representations and execution paths. It does not require identical byte layouts or numerical formats across devices.

The current implementation provides a foundation for this design. The Ascend mixed path retains incomplete pages in FP16, evaluates newly completed pages using independent K/V reconstruction errors, and consumes FP16 and INT8 pages within a custom decode attention operator. The CUDA codebase contains multiple layouts and low-precision attention paths. However, the two backends do not yet implement an identical selection policy, and the new Ascend path still reserves FP16-sized spans. We treat these as implementation gaps rather than completed systems contributions.

**Candidate contributions to substantiate before submission:**

1. A page-lifecycle-aware precision mechanism whose selection cost and quality benefit are justified against simpler policies at matched memory budgets.
2. A logical-to-physical cache interface that coordinates format selection, metadata consistency, and actual capacity management across accelerator backends.
3. Direct compressed-page attention implementations and a controlled evaluation that isolates quantization benefits from kernel, layout, and scheduling changes.

**[Revise this list around the final implemented novelty. Do not retain a contribution solely because it appears in this draft.]**

## 2. Background and Motivation

### 2.1 Logical tokens, physical pages, and stored bytes

Distinguish logical token capacity, valid KV payload, allocated page spans, pool reservations, metadata, and workspaces. In GQA, storage scales with KV heads rather than query heads.

### 2.2 Cache precision is different from attention compute precision

Describe storage format, scale granularity, query representation, accumulation, and output representation independently. Storing FP8 or INT8 does not by itself demonstrate native low-precision matrix execution.

### 2.3 Three measurements needed to motivate the design

- **[M1 pending]** At a fixed quality target, compare representation size, allocator capacity, and request latency.
- **[M2 pending]** At matched effective bits, compare fixed allocation, reconstruction-based allocation, and relevant importance-based policies.
- **[M3 pending]** Compare materializing dequantization with direct tile consumption, including write-time and metadata costs.

Use only new, protocol-controlled measurements. Do not import the excluded legacy GPU experiments as motivating examples.

## 3. Overview and System Contract

### 3.1 Scope

PSP-KV targets separate GPU-backed and NPU-backed serving deployments. It does not currently target a request distributed across NVIDIA and Ascend devices.

### 3.2 Proposed interface

Define a page action as a supported combination of K format, V format, scale layout, physical span, and attention reader. Specify which layer owns allocation, policy decisions, metadata publication, and fallback. Device capability is an input to action selection, not proof of fast execution.

### 3.3 Required invariants

These are design requirements to implement and test, not a claim that the current prototype supports every scenario:

- Every live logical page resolves to a valid physical representation.
- Payload, format, offsets, and scales observed by a reader belong to a consistent page version.
- A shared page is not converted while another request can observe incompatible state.
- Reclaimed physical storage is not reused before prior readers finish.
- Actual reserved memory, including metadata and temporary conversion space, respects the configured budget.
- Unsupported operations fail explicitly or use a separately validated fallback.

**[Figure: policy, page manager, capability interface, and two attention backends.]**

## 4. Precision Policy and Page Management

### 4.1 Implemented reconstruction criterion

For a completed page-head, let reconstructed keys and values be `Khat` and `Vhat`:

```text
eK = ||K - Khat||_F² / (||K||_F² + epsilon)
eV = ||V - Vhat||_F² / (||V||_F² + epsilon)
f(K,V) = max(eK, eV)
```

The implemented Ascend adaptive policy selects INT8 only when both errors are finite and `f(K,V) <= tau`; otherwise it retains FP16. Incomplete pages remain FP16. K and V have independent per-channel scales, but share the selected storage precision in this implementation.

The criterion measures quantization reconstruction error. It is not a measured semantic-importance score or a guarantee for arbitrary future attention queries. Its usefulness must be established by policy ablations and held-out quality evaluation. The current CUDA magnitude-based policy is distinct and must either be aligned or evaluated as a different policy.

### 4.2 Independent K/V controls

Specify scale estimation, quantization axes, and bitwidth selection separately. Identify supported pairs on each backend. **[Independent K/V bitwidths in the new Ascend mixed path: pending.]**

### 4.3 Page lifecycle and conversion

Explain allocation, mutable high-precision writes, page completion, candidate evaluation, conversion, publication, and retirement. The current single-stream prototype provides a subset. A complete concurrent protocol must specify ordering and shared-prefix behavior.

**[State-machine figure and publication protocol: pending implementation and validation.]**

### 4.4 Capacity management

Explain how physical storage released by conversion becomes available to other pages. Account for alignment, scales, formats, offsets, conversion workspaces, fragmentation, and high-precision tails.

The current new Ascend mixed path reserves FP16-sized spans. Its offline read-only compaction utility is not an online serving allocator. **[Online capacity mechanism and matched-policy allocator comparisons: pending.]**

### 4.5 Execution-aware selection — optional research extension

If implemented, define how measured execution costs affect action selection under memory and reconstruction constraints. Include conversion amortization and the supported-reader set. Label proxy quality constraints as proxies. **[No execution-aware optimizer is claimed by the current implementation.]**

## 5. Direct Attention and Runtime Integration

### 5.1 Common attention semantics

Describe page-format lookup, tile loading, conversion/scaling, QK, online softmax, PV, and split merging. State accumulation precision and numerical-reference methodology. Correctness against reconstructed KV is distinct from model quality against an unquantized cache.

### 5.2 RTX 5090 backend

**[Pending on-device validation.]** Document actual dispatch and instructions for each supported format, including query quantization where used. Explain layout, cooperative loading, GQA reuse, scale application, and split reduction. Do not infer a native Blackwell FP4 path from a software FP4 codec or a BTKV label.

### 5.3 Ascend backend

Describe the existing UB-tiled Vector mixed reader and complete attention. Identify remaining GM traffic, split workspaces, and scale processing. A future Cube path, if implemented, requires separate description and evidence. Native INT8 capability does not imply that the current Vector kernel performs INT8 Cube matmul.

### 5.4 vLLM integration and supported features

Describe actual page-table and metadata updates, scheduling, graph behavior, and request lifecycle. Explicitly separate supported eager requests from pending continuous-batching, prefix-sharing, and graph integration. Record backend versions and workload constraints.

## 6. Evaluation — all final results pending

### 6.1 Methodology

RTX 5090 and Ascend; fixed source snapshots; verified dispatch; common models and prompts when feasible. Compare both matched semantic configurations and backend-specific optimized configurations. Hold weights, sampling, request definitions, and timing boundaries constant within each experiment.

Use strong supported native baselines, fixed quantization, and the same custom attention with high-precision KV. Separate eager-controlled experiments from best-deployment configurations. Baselines should not be deprived of graph or batching optimizations merely because a new path lacks them.

### 6.2 End-to-end serving benefits

**[Table/figure pending]** Fixed-budget concurrency, TTFT, TPOT, request latency, tokens/s, and SLO goodput. Report non-beneficial regions as well as favorable workloads.

### 6.3 Policy and K/V ablations

**[Pending]** Fixed INT8, matched-rate random fallback, K-only, V-only, mean, max, and runnable relevant methods. Separate scale, bitwidth, and granularity effects.

### 6.4 Execution attribution

**[Pending]** High-precision versus low-precision cache with the same kernel, layout, scheduling, and graph mode; then isolate fused writes, direct reads, scale placement, and metadata reuse.

### 6.5 Quality and autoregressive stability

**[Pending final protocol]** Teacher-forced NLL, task accuracy, long-context tasks, and long-output stability. Set acceptable degradation before the final comparison and report paired uncertainty. Non-significant differences do not establish equivalence.

Existing Ascend task results are preliminary development evidence and must be revalidated under the final harness and configuration. Do not combine their accuracy with a different path's speed or memory result.

### 6.6 Allocation correctness and overhead

**[Pending]** Page reuse, conversion boundaries, shared-page behavior if supported, fragmentation, peak allocated/reserved memory, and conversion tail latency. Include conversion scratch and metadata in memory accounting.

### 6.7 Cross-backend interpretation

**[Pending]** Explain what is shared and what differs. Compare each backend with its own strong baseline; do not rank hardware from raw milliseconds without accounting for memory, model, and numerical differences.

## 7. Related Work

Organize around asymmetric KV quantization (KIVI, QAQ), mixed-precision policies (MiKV, KVTuner, HqeKV, MixKVQ), paged heterogeneous storage (Kitty, Minima-KV), and quantization–execution co-design (QServe, InnerQ). Discuss PagedAttention as the serving foundation. See the [literature audit](../PAPER_FEASIBILITY_2026-11-14.zh-CN.md) for primary-source links.

The final section must identify a concrete advance beyond the closest designs. A different device target or implementation language is not, by itself, that advance.

## 8. Discussion, Limitations, and Conclusion

Discuss the validated hardware/format range, the limits of reconstruction error as a quality proxy, workloads with no speed benefit, and unsupported runtime features. Do not infer a distributed contribution from single-device results.

**[Write the final conclusion only after the implemented mechanisms and evidence have stabilized.]**
