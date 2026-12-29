# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP16/INT8 mixed paged KV protocol, without a model-wide cache dtype switch."""

import math
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType

import torch

from vllm_ascend.ops.pspkv_decode import DecodeWorkspace, make_decode_workspace, validate_geometry

PAGE_SIZE = 128
HEAD_DIM = 128
HALF_PAGE_BYTES = PAGE_SIZE * HEAD_DIM * 2
MIXED_CUBE_SCRATCH_BYTES = 2 * 1024 * 1024
MIXED_GROUP_SCRATCH_BYTES = 6 * 1024 * 1024
MIXED_QUAD_SCRATCH_BYTES = 10 * 1024 * 1024
MIXED_QUAD_FLAG = 16777216
MIXED_QUAD_PACKED_VALUE_FLAG = 1 << 55
MIXED_QUAD_INFERRED_PV_MIN_NMSE = 1e-5
MIXED_GROUP_FLAG = 32768
MIXED_GROUP_RELAY_FLAG = 1048576
MIXED_GROUP_COMPACT_PV_FLAG = 4194304
MIXED_GROUP_COMPACT_QK_FLAG = 8388608
MIXED_GROUP_COUNTER_OFFSET = 1_919_360
MIXED_GROUP_COUNTER_STRIDE = 64
# Match mixed_cube.asc CORE_BYTES and CORES. The final 32 bytes per core
# retain unexpected proven-bound violations across replay/diagnostic resets.
MIXED_CUBE_STICKY_OFFSET = 20 * 92_224
MIXED_CUBE_STICKY_BYTES = 20 * 32
MIXED_CUBE_STAGE_OFFSET = MIXED_CUBE_STICKY_OFFSET + MIXED_CUBE_STICKY_BYTES + 20 * 2 * 704
MIXED_CUBE_STAGE_WORDS = 96
MIXED_CUBE_STAGE_MAGIC = 0x5053504B56545243
MIXED_CUBE_STAGE_FLAG = 4096
MIXED_QUAD_TRACE_MAGIC = 0x5053504B56545244
MIXED_QUAD_TRACE_FENCE_FLAG = 1 << 46
MIXED_QUAD_TRACE_DETAIL_OFFSET = MIXED_GROUP_COUNTER_OFFSET + 20 * MIXED_GROUP_COUNTER_STRIDE
MIXED_QUAD_TRACE_DETAIL_WORDS = 24
MIXED_QUAD_STAGE_NAMES = (
    "reserved",
    "wait_q_and_score_buffer",
    "wait_p_and_query_protocol",
    "wait_score",
    "wait_pv",
    "wait_query_relay_free",
    "query_prepare",
    "score_restore",
    "softmax_p_prepare",
    "pv_restore_accumulate",
    "qk_path_and_prefetch",
    "pv_path",
    "job_init",
    "job_tail",
    "query_protocol_wait",
    "timer_read_overhead",
)
MIXED_QUAD_EVENT_NAMES = (
    ("score_buffer_released", "p_published", "score_wait_returned", "pv_wait_returned"),
    ("query_prepare_begin", "q_published", "pv_protocol_released", "query_relay_wait_returned"),
    ("q_wait_begin", "q_wait_returned", "p_wait_begin", "p_wait_returned"),
)
MIXED_QUAD_TRACE_DETAIL_NAMES = (
    ("score_restore_end", "p_prepare_begin", "pv_restore_end"),
    (),
    ("qk_path_end", "pv_path_end"),
)
MIXED_CUBE_STAGE_NAMES = (
    "job_init",
    "wait_score",
    "relay",
    "score_restore",
    "softmax",
    "p_encode",
    "p_publish",
    "wait_pv",
    "pv_restore",
    "partial_write",
    "q_prepare",
    "wait_q",
    "qk_and_prefetch",
    "wait_p",
    "pv",
    "timer_read_overhead",
)
MIXED_CONTROL_BYTES = 64
CUBE_OPTIMIZATIONS = MappingProxyType(
    {
        "none": 0,
        "certificate": 1,
        "controls": 2,
        "pipeline": 6,
        "cast": 8,
        "all": 15,
        "rows": 31,
        "adaptive": 47,
        "rows_adaptive": 63,
        "query": 79,
        "rows_query": 95,
        "pmax": 143,
        "rows_pmax": 159,
        "codec": 223,
        "stream": 415,
        "resident": 671,
        "stream_resident": 927,
        "dual": 1439,
        "dual_resident": 1951,
        "deep": 3999,
        "dual_trace": 6047,
        "deep_trace": 8095,
        "vscale": 12191,
        "vscale_trace": 16287,
        "vscale_warm": 28575,
        "vscale_warm_trace": 32671,
        "group2": 61343,
        "group2_serial": 126879,
        "group2_events": 192415,
        "group2_pack": 323487,
        "group2_pipe": 454559,
        "group2_batch": 585631,
        "group2_batch_events": 716703,
        "group2_direct": 1109919,
        "group2_direct_batch": 1634207,
        "group2_direct_pipe": 1765279,
        "group2_compact": 4255647,
        "group2_direct_compact": 5828511,
        "group2_exchange": 12644255,
        "group2_direct_exchange": 14217119,
        "group4": 22605727,
        "group4_prefetch": 56160159,
        "group4_rect": 64548767,
        "group4_events": 64679839,
        "group4_pbridge": 123269023,
        "group4_restore": 190377887,
        "group4_bridge_restore": 257486751,
        "group4_resident": 525922207,
        "group4_softmax": 727248799,
        "group4_softmax_bridge": 794357663,
        "group4_softmax_resident": 1062793119,
        "group4_guard": 729345951,
        "group4_command": 1800990623,
        "group4_fused": 1803087775,
        "group4_banks": 3948474271,
        "group4_banks_events": 3948605343,
        "group4_ring": 8243441567,
        "group4_ring_events": 8243572639,
        "group4_value": 10390925215,
        "group4_banks_value": 12538408863,
        "group4_banks_events_value": 12538539935,
        "group4_ring_value": 16833376159,
        "group4_ring_events_value": 16833507231,
        "group4_banks_pipe": 21128474527,
        "group4_banks_pipe_value": 29718409119,
        "group4_ring_pipe_value": 34013376415,
        "group4_exchange": 36160728991,
        "group4_exchange_value": 44750663583,
        "group4_exchange_banks_value": 46898147231,
        "group4_exchange_banks_events_value": 46898278303,
        "group4_exchange_ring_value": 51193114527,
        "group4_exchange_banks_pipe_value": 64078147487,
        "group4_exchange_ring_pipe_value": 68373114783,
        "group4_cert_q": 115617755039,
        "group4_cert_p": 184337231775,
        "group4_cert_qp": 253056708511,
        "group4_binary_q": 321776185247,
        "group4_binary_p": 596654092191,
        "group4_binary_qp": 871531999135,
        "group4_binary_qp_plain": 826434711455,
        "group4_chunk_softmax": 1146409906079,
        "group4_chunk": 3345433161631,
        "group4_chunk_cert": 3551591591839,
        "group4_chunk_binary": 4170066882463,
        "group4_chunk_plain": 3300335873951,
        "group4_fixed2": 8842991300511,
        "group4_vscale_batch": 17639084322719,
        "group4_fixed2_vscale_batch": 26435177344927,
        "group4_fixed2_chunk": 12141526183839,
        "group4_unity": 35231270367135,
        "group4_fixed2_unity": 44027363389343,
        "group4_vscale_batch_unity": 52823456411551,
        "group4_fixed2_vscale_batch_unity": 61619549433759,
        "group4_wait_trace": 61619549437855,
        "group4_wait_fenced": 131988293615519,
        "group4_p_proven": 202357037789087,
        "group4_p_proven_trace": 202357037793183,
        "group4_score2": 343094526144415,
        "group4_score2_trace": 343094526148511,
        "group4_score2_p_proven": 483832014499743,
        "group4_score2_p_proven_trace": 483832014503839,
        "group4_p_pipeline": 624569502855071,
        "group4_p_pipeline_proven": 765306991210399,
        "group4_p_pipeline_trace": 624569502859167,
        "group4_p_pipeline_proven_trace": 765306991214495,
        "group4_p_pipeline_bridge": 765307058319263,
        "group4_p_pipeline_l1": 1891206965161887,
        "group4_p_pipeline_batch": 3017106872004511,
        "group4_p_pipeline_l1_batch": 4143006778847135,
        "group4_p_pipeline_l1_batch_trace": 4143006778851231,
        "group4_p_pipeline_l1_static": 5268906685689759,
        "group4_p_pipeline_l1_static_batch": 7520706499375007,
        "group4_q_publish": 9772506245951391,
        "group4_q_publish_row_bounds": 27786904755433375,
        "group4_q_publish_row_bounds_trace": 27786904755433375 | MIXED_CUBE_STAGE_FLAG,
        "group4_q_publish_row_bounds_q_batch": 99844498793361311,
        "group4_q_publish_row_bounds_q_batch_trace": 99844498793361311 | MIXED_CUBE_STAGE_FLAG,
        "group4_q_double_buffer": 244241161845927839,
        "group4_q_double_buffer_trace": 244241161845927839 | MIXED_CUBE_STAGE_FLAG,
        "group4_kv_lookahead": 532471542292606879,
        "group4_kv_lookahead_trace": 532471542292606879 | MIXED_CUBE_STAGE_FLAG,
        "group4_p_direct_publish": 827457313657515935,
        "group4_p_direct_publish_trace": 827457313657515935 | MIXED_CUBE_STAGE_FLAG,
        "group4_q_publish_row_bounds_packed_v": 27786904755433375 | MIXED_QUAD_PACKED_VALUE_FLAG,
    }
)


class PrecisionPolicy(IntEnum):
    FP16 = 0
    INT8 = 1
    ADAPTIVE = 2


@dataclass(frozen=True)
class MixedPolicy:
    mode: PrecisionPolicy = PrecisionPolicy.ADAPTIVE
    max_nmse: float = 1e-5

    def __post_init__(self):
        if not isinstance(self.mode, int) or isinstance(self.mode, bool) or self.mode not in tuple(PrecisionPolicy):
            raise ValueError("Only FP16, INT8 and adaptive FP16/INT8 policies are supported")
        if not math.isfinite(self.max_nmse) or not 0 <= self.max_nmse <= 1:
            raise ValueError("NMSE threshold must be finite and in [0,1]")


@dataclass(frozen=True)
class MixedCache:
    key: torch.Tensor
    value: torch.Tensor
    formats: torch.Tensor
    offsets: torch.Tensor
    key_scales: torch.Tensor
    value_scales: torch.Tensor
    errors: torch.Tensor
    writable: bool = True
    packed_value: bool = False

    @property
    def pages(self):
        return self.formats.shape[0]

    @property
    def kv_heads(self):
        return self.formats.shape[1]


def make_mixed_cache(pages, kv_heads, device, *, key_arena=None, value_arena=None, packed_value=False):
    if pages < 1 or kv_heads < 1:
        raise ValueError("Positive page/head counts required")
    arena_bytes = pages * kv_heads * HALF_PAGE_BYTES
    arenas = []
    for arena in (key_arena, value_arena):
        if arena is None:
            arena = torch.empty(arena_bytes, dtype=torch.uint8, device=device)
        if arena.dtype != torch.uint8 or arena.ndim != 1 or arena.numel() != arena_bytes or not arena.is_contiguous():
            raise ValueError("Initial arenas must reserve one FP16 span per page/head")
        if arena.device != torch.device(device):
            raise ValueError("Arena device mismatch")
        arenas.append(arena)
    return MixedCache(
        key=arenas[0],
        value=arenas[1],
        formats=torch.zeros(pages, kv_heads, 8, dtype=torch.int32, device=device),
        offsets=(torch.arange(pages * kv_heads, dtype=torch.int64, device=device) * HALF_PAGE_BYTES).view(
            pages, kv_heads
        ),
        key_scales=torch.ones(pages, kv_heads, HEAD_DIM, dtype=torch.float32, device=device),
        value_scales=torch.ones(pages, kv_heads, HEAD_DIM, dtype=torch.float32, device=device),
        errors=torch.full((pages, kv_heads, 8), torch.nan, dtype=torch.float32, device=device),
        packed_value=packed_value,
    )


def mixed_write(key, value, slots, closing_slots, cache, status, policy):
    """Append to FP16 tails, then select/compress only newly completed pages.

    Inputs for a page must be append-only, with distinct token slots. A fresh
    page starts at offset 0 (which resets precision on physical block reuse).
    Closing slots are unique physical slots ending in 127, computed once for
    a forward and shared across layers. Existing closed INT8 pages are read-only.
    """
    if not cache.writable:
        raise ValueError("Compacted snapshots are read-only")
    # Keep the original call signature for archived libraries.
    layout = {"packed_value": True} if cache.packed_value else {}
    torch.ops.pspkv_ascend_mixed.write(
        key,
        value,
        cache.key,
        cache.value,
        slots,
        closing_slots,
        cache.formats,
        cache.offsets,
        cache.key_scales,
        cache.value_scales,
        cache.errors,
        status,
        int(policy.mode),
        policy.max_nmse,
        **layout,
    )


def mixed_write_decode(key, value, slots, cache, status, policy):
    """Append and seal in one launch with at most one live slot per physical page."""
    if not cache.writable:
        raise ValueError("Compacted snapshots are read-only")
    torch.ops.pspkv_ascend_mixed.write_decode(
        key,
        value,
        cache.key,
        cache.value,
        slots,
        cache.formats,
        cache.offsets,
        cache.key_scales,
        cache.value_scales,
        cache.errors,
        status,
        int(policy.mode),
        policy.max_nmse,
        cache.packed_value,
    )


def mixed_write_prefill(key, value, slots, ranges, cache, status, policy):
    """Directly encode fresh pages described by (source start, token count).

    The descriptors partition the complete fresh prompts; physical pages must
    be distinct, and token slots within each descriptor must be consecutive.
    Device diagnostics have shape [descriptors, kv_heads, 8].
    """
    if not cache.writable:
        raise ValueError("Compacted snapshots are read-only")
    layout = {"packed_value": True} if cache.packed_value else {}
    torch.ops.pspkv_ascend_mixed.write_prefill(
        key,
        value,
        cache.key,
        cache.value,
        slots,
        ranges,
        cache.formats,
        cache.offsets,
        cache.key_scales,
        cache.value_scales,
        cache.errors,
        status,
        int(policy.mode),
        policy.max_nmse,
        **layout,
    )


def mixed_decode(query, lengths, tables, cache: MixedCache, workspace: DecodeWorkspace, softmax_scale=None):
    if cache.packed_value:
        raise ValueError("Packed V requires the matching Cube reader")
    torch.ops.pspkv_ascend_mixed.decode(
        query,
        cache.key,
        cache.value,
        cache.formats,
        cache.offsets,
        cache.key_scales,
        cache.value_scales,
        lengths,
        tables,
        workspace.output,
        workspace.partials,
        workspace.logsumexp,
        workspace.status,
        workspace.splits,
        HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale,
    )
    return workspace.output


@dataclass(frozen=True)
class MixedComputePolicy:
    """Additional Q reconstruction guard; KV selection stays in MixedPolicy."""

    int8_qk: bool = True
    max_query_nmse: float = 1e-5
    int8_pv: bool = False
    max_probability_nmse: float = 1e-5
    int8_components: int = 1
    optimization: str = "none"

    def __post_init__(self):
        if not isinstance(self.int8_qk, bool):
            raise ValueError("int8_qk must be boolean")
        if not math.isfinite(self.max_query_nmse) or not 0 <= self.max_query_nmse <= 1:
            raise ValueError("Query NMSE threshold must be finite and in [0,1]")
        if not isinstance(self.int8_pv, bool):
            raise ValueError("int8_pv must be boolean")
        if not math.isfinite(self.max_probability_nmse) or not 0 <= self.max_probability_nmse <= 1:
            raise ValueError("Probability NMSE threshold must be finite and in [0,1]")
        if type(self.int8_components) is not int or self.int8_components not in (1, 2):
            raise ValueError("Q/P INT8 components must be 1 or 2")
        if not isinstance(self.optimization, str) or self.optimization not in CUBE_OPTIMIZATIONS:
            raise ValueError("Unknown mixed Cube optimization")
        if self.optimization != "none" and self.int8_components == 1 and self.int8_pv:
            raise ValueError("Single-component Cube optimizations do not support INT8 PV")
        if (
            self.optimization in ("adaptive", "rows_adaptive", "query", "rows_query", "codec")
            and self.int8_qk
            and self.int8_components != 2
        ):
            raise ValueError("Adaptive components require an explicit paired INT8 engine")

        if self.optimization_flags & MIXED_GROUP_FLAG and self.int8_components != 2 and (self.int8_qk or self.int8_pv):
            raise ValueError("Grouped pages require a paired INT8 engine")
        if (
            self.optimization_flags & MIXED_QUAD_PACKED_VALUE_FLAG
            and (self.int8_qk or self.int8_pv)
            and (not self.int8_pv or self.max_probability_nmse < MIXED_QUAD_INFERRED_PV_MIN_NMSE)
        ):
            raise ValueError("Packed V requires the inferred INT8 PV route")

    @property
    def optimization_flags(self):
        return CUBE_OPTIMIZATIONS[self.optimization]

    @property
    def packed_value(self):
        return self.int8_pv and bool(self.optimization_flags & MIXED_QUAD_PACKED_VALUE_FLAG)


DEFAULT_COMPUTE_POLICY = MixedComputePolicy()
MIXED_ALTERNATE_ARITHMETIC_FLAGS = (1 << 38) | (1 << 39) | (1 << 40)


def cube_stage_statistics(workspace, policy):
    """Explicit untimed CPU readback of diagnostic-only instrumented kernels.

    Legacy trace kernels add completion barriers. Quad passive traces retain
    existing barriers; their Scalar writes still perturb scheduling. Scalar
    issue intervals around pipe-scoped waits require independent calibration
    before they can be interpreted as exposed stalls.
    Sums across cores/actors are work totals, not serial wall-time shares.
    Events sample the first job's first eight pages/groups in each core only.
    """
    if not policy.optimization_flags & MIXED_CUBE_STAGE_FLAG:
        raise ValueError("Stage statistics require an explicit trace specialization")
    quad = bool(policy.optimization_flags & MIXED_QUAD_FLAG)
    fenced = bool(policy.optimization_flags & MIXED_QUAD_TRACE_FENCE_FLAG)
    magic = MIXED_QUAD_TRACE_MAGIC if quad else MIXED_CUBE_STAGE_MAGIC
    stage_names = MIXED_QUAD_STAGE_NAMES if quad else MIXED_CUBE_STAGE_NAMES
    cores = min(20, math.prod(workspace.diagnostics.shape[:3]))
    size = cores * 3 * MIXED_CUBE_STAGE_WORDS * 8
    data = workspace.scratch[MIXED_CUBE_STAGE_OFFSET : MIXED_CUBE_STAGE_OFFSET + size].view(torch.int64).cpu()
    data = data.reshape(cores, 3, MIXED_CUBE_STAGE_WORDS).tolist()
    sampled = quad and data[0][0][6] == 1
    if sampled:
        size = cores * 3 * MIXED_QUAD_TRACE_DETAIL_WORDS * 8
        details = (
            workspace.scratch[MIXED_QUAD_TRACE_DETAIL_OFFSET : MIXED_QUAD_TRACE_DETAIL_OFFSET + size]
            .view(torch.int64)
            .cpu()
            .reshape(cores, 3, 8, 3)
            .tolist()
        )
    records = []
    for core, actors in enumerate(data):
        for role, row in enumerate(actors):
            if row[:4] != [magic, policy.optimization_flags, role, core]:
                raise RuntimeError("Stage counters are absent, stale, or from another specialization")
            if row[5] < row[4]:
                raise RuntimeError("Invalid diagnostic actor interval")
            stages = {}
            for index, name in enumerate(stage_names):
                count, total, maximum = row[8 + 3 * index : 11 + 3 * index]
                if count < 0 or total < 0 or maximum < 0 or maximum > total:
                    raise RuntimeError("Invalid diagnostic stage counters")
                stages[name] = dict(count=count, total_us=total / 50, max_us=maximum / 50)
            record = dict(
                core=core,
                role=("aiv0", "aiv1", "aic")[role],
                begin_tick=row[4],
                end_tick=row[5],
                span_us=(row[5] - row[4]) / 50,
                stages=stages,
                events=[row[64 + 4 * index : 68 + 4 * index] for index in range(8)],
            )
            if quad:
                record["event_names"] = MIXED_QUAD_EVENT_NAMES[role]
            if sampled:
                if row[6] != 1:
                    raise RuntimeError("Inconsistent Quad trace detail version")
                names = MIXED_QUAD_TRACE_DETAIL_NAMES[role]
                record["detail_names"] = names
                record["details"] = [sample[: len(names)] for sample in details[core][role]]
            records.append(record)
    if quad:
        return dict(
            kind="instrumented-quad-MTE2-completion-control" if fenced else "instrumented-quad-passive",
            scope="last completed instrumented launch; first-job eight-group event sample per core",
            cycle_frequency_mhz=50,
            wait_interval_semantics=(
                "MTE2-to-Scalar completion fences added; altered overlap, not natural stalls"
                if fenced
                else "Scalar issue intervals; wait blocking must be verified with the calibration probe"
            ),
            event_semantics="Scalar timestamps at flag issue/wait return; flags may complete later",
            overhead="Scalar counter writes perturb scheduling; measure overhead against untraced baseline",
            records=records,
        )
    return dict(
        kind="instrumented-stage-isolation; extra barriers perturb the pipeline",
        scope="last completed instrumented launch; first-job eight-page event sample per core",
        cycle_frequency_mhz=50,
        records=records,
    )


@dataclass(frozen=True)
class MixedCubeWorkspace:
    decode: DecodeWorkspace
    scratch: torch.Tensor
    diagnostics: torch.Tensor
    routes: torch.Tensor | None = None


def make_mixed_cube_workspace(query, kv_heads, splits=8, *, decode=None, policy=DEFAULT_COMPUTE_POLICY, max_pages=None):
    validate_geometry(query.shape[0], query.shape[1], kv_heads, PAGE_SIZE, splits)
    quad_trace = policy.optimization_flags & (MIXED_QUAD_FLAG | MIXED_CUBE_STAGE_FLAG)
    if quad_trace == (MIXED_QUAD_FLAG | MIXED_CUBE_STAGE_FLAG) and (
        query.shape[1] // kv_heads > 2 or not (policy.int8_qk or policy.int8_pv)
    ):
        raise ValueError("Quad trace requires GQA <= 2 and an enabled INT8 QK or PV engine")
    if decode is None:
        decode = make_decode_workspace(query, splits)
    if decode.splits != splits or decode.output.shape != query.shape:
        raise ValueError("Cube decode workspace geometry mismatch")
    routes = None
    if policy.optimization_flags:
        control_pages = max_pages if policy.optimization_flags & 2 else 0
        if (
            not isinstance(control_pages, int)
            or isinstance(control_pages, bool)
            or control_pages < 0
            or (policy.optimization_flags & 2 and control_pages == 0)
        ):
            raise ValueError("Page control optimization requires a positive max_pages")
        routes = torch.empty(
            query.shape[0] * kv_heads * control_pages * MIXED_CONTROL_BYTES,
            dtype=torch.uint8,
            device=query.device,
        )
    return MixedCubeWorkspace(
        decode,
        torch.zeros(
            MIXED_QUAD_SCRATCH_BYTES
            if policy.optimization_flags & MIXED_QUAD_FLAG
            else MIXED_GROUP_SCRATCH_BYTES
            if policy.optimization_flags & MIXED_GROUP_FLAG
            else MIXED_CUBE_SCRATCH_BYTES,
            dtype=torch.uint8,
            device=query.device,
        ),
        torch.empty(
            query.shape[0],
            splits,
            kv_heads,
            16 if policy.optimization_flags else 8,
            dtype=torch.float32,
            device=query.device,
        ),
        routes,
    )


def mixed_cube_decode(query, lengths, tables, cache, workspace, policy=DEFAULT_COMPUTE_POLICY, softmax_scale=None):
    """Mixed FP16/INT8 pages; only guarded INT8 pages use INT8 QK Mmad.

    PV defaults to FP16 with FP32 accumulation. Optional INT8 PV has a
    separate probability reconstruction guard. All guards run on device
    per page/GQA group, including replay. They never change a sealed page's
    stored format or weaken the existing K/V NMSE criterion.
    """
    if cache.packed_value != policy.packed_value:
        raise ValueError("Packed V writer and reader must use the same layout")
    if policy.packed_value and query.shape[1] > 2 * cache.kv_heads:
        raise ValueError("Packed V requires GQA <= 2")
    decode = workspace.decode
    route_args = ()
    if policy.optimization_flags:
        if workspace.routes is None or workspace.diagnostics.shape[-1] != 16:
            raise ValueError("Allocate an optimized workspace before graph capture")
        if workspace.routes.numel() < (
            query.shape[0] * cache.kv_heads * tables.shape[1] * MIXED_CONTROL_BYTES
            if policy.optimization_flags & 2
            else 0
        ):
            raise ValueError("Page control capacity is smaller than the current block table")
        route_args = (workspace.routes,)
        if policy.int8_components == 2:
            op = torch.ops.pspkv_ascend_mixed.cube_pair_opt
            extra = (policy.int8_pv, policy.max_probability_nmse, policy.optimization_flags)
        else:
            op = torch.ops.pspkv_ascend_mixed.cube_opt
            extra = (policy.optimization_flags,)
    elif policy.int8_components == 2:
        op = torch.ops.pspkv_ascend_mixed.cube_pair
        extra = (policy.int8_pv, policy.max_probability_nmse)
    else:
        op = torch.ops.pspkv_ascend_mixed.cube_pv if policy.int8_pv else torch.ops.pspkv_ascend_mixed.cube
        extra = (policy.max_probability_nmse,) if policy.int8_pv else ()
    op(
        query,
        cache.key,
        cache.value,
        cache.formats,
        cache.offsets,
        cache.key_scales,
        cache.value_scales,
        lengths,
        tables,
        decode.output,
        decode.partials,
        decode.logsumexp,
        decode.status,
        workspace.scratch,
        workspace.diagnostics,
        *route_args,
        decode.splits,
        HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale,
        policy.int8_qk,
        policy.max_query_nmse,
        *extra,
    )
    return decode.output


def cube_diagnostics(workspace):
    """Untimed audit only: report actual paths, including Q guard rejections."""
    data = workspace.diagnostics.cpu()
    sticky = workspace.scratch[MIXED_CUBE_STICKY_OFFSET : MIXED_CUBE_STICKY_OFFSET + MIXED_CUBE_STICKY_BYTES].cpu()
    result = dict(
        int8_qk_tiles=int(data[..., 0].sum()),
        query_fallback_tiles=int(data[..., 1].sum()),
        fp16_page_tiles=int(data[..., 2].sum()),
        max_observed_query_nmse=float(data[..., 3].max()),
        status_nonzero=bool(data[..., 4].any()),
        int8_pv_tiles=int(data[..., 5].sum()),
        probability_fallback_tiles=int(data[..., 6].sum()),
        max_observed_probability_nmse=float(data[..., 7].max()),
        budget_violation=bool(sticky.any()),
    )
    if data.shape[-1] == 16:
        result.update(
            max_query_nmse_upper_bound=float(data[..., 8].max()),
            max_probability_nmse_upper_bound=float(data[..., 9].max()),
            query_certificate_tiles=int(data[..., 10].sum()),
            probability_certificate_tiles=int(data[..., 11].sum()),
            query_single_tiles=int(data[..., 12].sum()),
            probability_single_tiles=int(data[..., 13].sum()),
            query_pair_tiles=int(data[..., 14].sum()),
            probability_pair_tiles=int(data[..., 15].sum()),
        )
    if workspace.scratch.numel() in (MIXED_GROUP_SCRATCH_BYTES, MIXED_QUAD_SCRATCH_BYTES):
        cores = min(20, math.prod(workspace.diagnostics.shape[:3]))
        counters = (
            workspace.scratch[
                MIXED_GROUP_COUNTER_OFFSET : MIXED_GROUP_COUNTER_OFFSET + cores * MIXED_GROUP_COUNTER_STRIDE
            ]
            .view(torch.int32)
            .reshape(cores, -1)
            .cpu()
        )
        for index, name in enumerate(("qk_joined", "pv_joined", "qk_serial", "pv_serial", "groups", "pages")):
            result["grouped_" + name] = int(counters[:, index].sum())
    return result


def snapshot_statistics(cache, page_tokens):
    """Untimed audit only. page_tokens maps physical page -> live token count."""
    formats = cache.formats[..., 0].cpu()
    counts = dict(fp16_page_heads=0, int8_page_heads=0)
    payload, span = 0, 0
    for page, tokens in page_tokens.items():
        if not 0 <= page < cache.pages or not 1 <= tokens <= PAGE_SIZE:
            raise ValueError("Invalid live page/token count")
        for code in formats[page].tolist():
            if code not in (0, 1) or (tokens < PAGE_SIZE and code != 0):
                raise ValueError("Invalid precision or quantized incomplete tail")
            counts["int8_page_heads" if code else "fp16_page_heads"] += 1
            width = 1 if code else 2
            payload += tokens * HEAD_DIM * width * 2
            span += PAGE_SIZE * HEAD_DIM * width * 2
    return dict(
        **counts,
        valid_kv_payload_bytes=payload,
        active_page_span_bytes=span,
        arena_reserved_bytes=(cache.key.numel() + cache.value.numel()),
        metadata_reserved_bytes=sum(
            t.numel() * t.element_size()
            for t in (cache.formats, cache.offsets, cache.key_scales, cache.value_scales, cache.errors)
        ),
    )


def compact_snapshot(cache, live_pages):
    """Offline read-only packing; not a serving allocator or hot-path operation.

    This demonstrates actual variable byte offsets and allocation savings for
    a snapshot. The original vLLM scheduler still reserves FP16-sized blocks.
    Retaining both source and result simultaneously increases peak memory.
    """
    live_pages = tuple(live_pages)
    if len(live_pages) != len(set(live_pages)):
        raise ValueError("Duplicate live pages are not a compact snapshot")
    formats = cache.formats[..., 0].cpu()
    offsets = cache.offsets.cpu()
    new_offsets = torch.full_like(offsets, -1)
    parts_k, parts_v = [], []
    cursor = 0
    for page in live_pages:
        if not 0 <= page < cache.pages:
            raise ValueError("Page outside cache")
        for head in range(cache.kv_heads):
            code = int(formats[page, head])
            if code not in (0, 1):
                raise ValueError("Invalid precision")
            size = HALF_PAGE_BYTES if code == 0 else HALF_PAGE_BYTES // 2
            offset = int(offsets[page, head])
            if offset < 0 or offset % 32 or offset + size > cache.key.numel():
                raise ValueError("Invalid source span")
            new_offsets[page, head] = cursor
            cursor += size
            parts_k.append(cache.key[offset : offset + size])
            parts_v.append(cache.value[offset : offset + size])
    if not parts_k:
        raise ValueError("At least one live page required")
    return MixedCache(
        torch.cat(parts_k),
        torch.cat(parts_v),
        cache.formats,
        new_offsets.to(cache.key.device),
        cache.key_scales,
        cache.value_scales,
        cache.errors,
        writable=False,
        packed_value=cache.packed_value,
    )


def closing_indices(lengths, query_ends, decode):
    """CPU scheduling metadata only; no device data is read here."""
    if decode:
        return [i for i, length in enumerate(lengths) if length > 0 and length % 128 == 0]
    indices = []
    start = 0
    if len(lengths) != len(query_ends):
        raise ValueError("Query and sequence counts differ")
    for length, end in zip(lengths, query_ends):
        if end - start != length:
            raise NotImplementedError("Cached-prefix or continuing/chunked prefill is not yet supported")
        indices.extend(range(start + 127, end, 128))
        start = end
    return indices


def fresh_page_ranges(lengths, query_ends):
    """Partition CPU fresh-prompt metadata without reading device slot maps."""
    closing_indices(lengths, query_ends, False)
    result = []
    first = 0
    for length, end in zip(lengths, query_ends):
        if length < 0:
            raise ValueError("Fresh prompt lengths must be nonnegative")
        result.extend((start, min(128, end - start)) for start in range(first, end, 128))
        first = end
    return result
