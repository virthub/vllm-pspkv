# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Virthub <-> PSP-KV precision reconciliation and sidecar adapter.

These are pure CPU tests of the mapping layer that lets Virthub's storage
daemon describe a PSP-KV cache: the precision taxonomy, per-block byte sizes,
variable-stride offsets, and the packed sidecar the connector ships per block.
"""

import struct

from vllm.v1.attention.psp_kv_virthub import (
    PspKvBasePrecision,
    PspKvSidecarDescriptor,
    VirthubPrecisionLevel,
    block_bytes,
    compute_block_offsets,
    fp32_to_e8m0,
    serialize_sidecar,
    sidecar_to_tables,
    virthub_precision_to_base,
)


def test_precision_level_mapping():
    assert (
        virthub_precision_to_base(VirthubPrecisionLevel.Fp16)
        == PspKvBasePrecision.Lossless
    )
    assert (
        virthub_precision_to_base(VirthubPrecisionLevel.Fp8)
        == PspKvBasePrecision.Fp8E4M3
    )
    assert (
        virthub_precision_to_base(VirthubPrecisionLevel.Fp8Residual)
        == PspKvBasePrecision.Fp8E4M3
    )
    assert (
        virthub_precision_to_base(VirthubPrecisionLevel.Pruned)
        == PspKvBasePrecision.Fp4
    )
    # The fp8 float format is selectable.
    assert (
        virthub_precision_to_base(VirthubPrecisionLevel.Fp8, "e5m2")
        == PspKvBasePrecision.Fp8E5M2
    )
    # Raw ints work too (the sidecar stores a u8).
    assert virthub_precision_to_base(1) == PspKvBasePrecision.Fp8E4M3


def test_block_bytes_per_precision():
    # block_size=16, head_size=128, 2 KV heads, scalar_size=2 (fp16/bf16)
    assert block_bytes(0, 2, 16, 128, 2) == 16 * 128 * 2 * 2  # lossless: 2 B/elem
    assert block_bytes(1, 2, 16, 128, 2) == 16 * 128 * 1 * 2  # fp8: 1 B/elem
    assert block_bytes(3, 2, 16, 128, 2) == 16 * 128 // 2 * 2  # fp4: 0.5 B/elem


def test_compute_block_offsets_cumulative():
    precisions = [0, 1, 3]  # lossless, fp8, fp4
    offsets = compute_block_offsets(
        precisions, num_kv_heads=2, block_size=16, head_size=128
    )
    assert offsets == [
        0,
        block_bytes(0, 2, 16, 128),
        block_bytes(0, 2, 16, 128) + block_bytes(1, 2, 16, 128),
    ]


def test_sidecar_to_tables():
    base = 0x1000
    sidecars = [
        PspKvSidecarDescriptor(data_page_base_ptr=base + 0, base_precision=0),
        PspKvSidecarDescriptor(data_page_base_ptr=base + 8192, base_precision=1),
        PspKvSidecarDescriptor(data_page_base_ptr=base + 12288, base_precision=3),
    ]
    precision_table, block_offsets = sidecar_to_tables(sidecars, buffer_base_ptr=base)
    assert precision_table == [0, 1, 3]
    assert block_offsets == [0, 8192, 12288]


def test_fp32_to_e8m0():
    assert fp32_to_e8m0(1.0) == 127
    assert fp32_to_e8m0(2.0) == 128
    assert fp32_to_e8m0(0.5) == 126
    # A non-positive scale means "unset" and maps to the identity scale.
    assert fp32_to_e8m0(0.0) == 127
    assert fp32_to_e8m0(-1.0) == 127


def test_serialize_sidecar_wire_layout():
    blob = serialize_sidecar(
        1, [1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0], data_page_base_ptr=4096
    )
    assert len(blob) == 64
    # Header: 3 x u64 LE + 4 x u8, then 8 scale bytes, then 28 padding bytes.
    (data_ptr, residual, mask, base, comp, group, flags) = struct.unpack_from(
        "<QQQBBBB", blob, 0
    )
    assert data_ptr == 4096
    assert residual == 0
    assert mask == 0xFFFFFFFFFFFFFFFF
    assert (base, comp, group, flags) == (1, 1, 1, 0)
    assert list(blob[28:36]) == [127, 128, 126, 127, 127, 127, 127, 127]
    assert blob[36:] == bytes(28)


def test_serialize_sidecar_compression_level_mapping():
    # fp4 (3) maps to the pruned policy tier (compression_level=3).
    blob = serialize_sidecar(3)
    assert struct.unpack_from("<BBBB", blob, 24) == (3, 3, 1, 0)


def test_virthub_connector_sync_block_pool_contract():
    """The virthub connector must override bind_gpu_block_pool synchronously.

    The v1 base contract (bind_kv_cache_manager) calls the hook without
    awaiting; an async override is created and never awaited, which drops the
    GPU block-pool binding and spams a RuntimeWarning per engine startup.
    """
    import inspect
    import sys
    from pathlib import Path

    bindings_dir = (
        Path(__file__).resolve().parents[3] / "tools" / "virthub"
        / "bindings" / "python"
    )
    sys.path.insert(0, str(bindings_dir))
    try:
        from virthub import vllm as virthub_vllm
    finally:
        sys.path.remove(str(bindings_dir))
    assert not inspect.iscoroutinefunction(
        virthub_vllm.VirthubKVConnectorV2.bind_gpu_block_pool
    )
    assert not inspect.iscoroutinefunction(
        virthub_vllm.VirthubKVConnectorV1.bind_gpu_block_pool
    )


def test_sidecar_v2_k_format_bitmap_roundtrip():
    """Sidecar v2 packs the per-group K-format bitmap into the reserved bytes."""
    from vllm.v1.attention.psp_kv_virthub import (
        deserialize_sidecar,
        pack_k_format_bitmap,
        serialize_sidecar,
    )

    fmts = [[1, 1, 3, 3, 3, 3, 3, 3]] * 4  # 4 heads, groups 2..7 fp4
    bitmap = pack_k_format_bitmap(fmts)
    blob = serialize_sidecar(1, [1.0, 2.0, 0.5, 0.25], 4096, bitmap)
    desc, got_bitmap = deserialize_sidecar(blob)
    assert desc.base_precision == 1
    assert desc.data_page_base_ptr == 4096
    assert got_bitmap == bitmap
    assert desc.per_head_scale_e8m0[:4] != [0, 0, 0, 0]  # scales survived


def test_sidecar_v1_backward_compat_bitmap_zero():
    """A v1 sidecar (all-zero padding) deserializes as bitmap 0 (all fp8)."""
    from vllm.v1.attention.psp_kv_virthub import (
        deserialize_sidecar,
        serialize_sidecar,
    )

    blob = serialize_sidecar(3, None, 0)
    assert len(blob) == 64
    desc, bitmap = deserialize_sidecar(blob)
    assert desc.base_precision == 3
    assert bitmap == 0


def test_variable_stride_block_bytes_and_offsets():
    """Variable-stride sizes: fp4 groups halve the K region per block."""
    from vllm.v1.attention.psp_kv_virthub import (
        compute_variable_block_offsets,
        pack_k_format_bitmap,
        variable_block_bytes,
    )

    # 8 heads x 8 groups: 2 fp8 + 6 fp4 per head.
    fmts = [[1, 1, 3, 3, 3, 3, 3, 3]] * 8
    bitmap = pack_k_format_bitmap(fmts)
    kv, block, head = 8, 128, 128
    size = variable_block_bytes(bitmap, 3, kv, block, head, 8)
    # K = (2*16 + 6*8) * 128 * 8 = 81920; V (fp4) = 128*64*8 = 65536.
    assert size == 81920 + 65536
    # Two blocks: an all-fp8 block and the mixed block, both with fp4 V.
    offsets = compute_variable_block_offsets(
        [3, 3], [0, bitmap], kv, block, head, 8
    )
    assert offsets[0] == 0
    assert offsets[1] == 128 * 128 * 8 + 65536  # all-fp8 K + fp4 V
