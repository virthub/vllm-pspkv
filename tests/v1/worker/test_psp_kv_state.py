# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the PSP-KV state module.

Covers the pure configuration-resolution functions (env/TOML precedence,
precision-code mapping, format-generation validation) and the page-geometry
rules computed by ``PSPKVState.__init__`` (default K/V formats, adaptive
reservations, the published ``PSPKV_AVG_BYTES`` budget, and the fail-closed
rejections). Everything here runs on CPU with a minimal on-disk model config;
no CUDA device, weights, or compiled extension is needed.
"""

import json
import os

import pytest
import torch

from vllm.config import ModelConfig, VllmConfig
from vllm.v1.worker.psp_kv_state import (
    PSPKVState,
    _FMT_BYTES,
    _check_psp_kv_format_generation,
    _inner_precision_to_code,
    _read_psp_kv_format_generation,
    _read_psp_kv_precision,
    _read_psp_kv_storage_mode,
    psp_kv_block_size,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# Minimal Llama-style architecture: enough for ModelConfig to resolve heads,
# layers, and head size without any weights or tokenizer downloads.
_MODEL_CONFIG_JSON = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 1024,
    "intermediate_size": 2816,
    "num_attention_heads": 16,
    "num_hidden_layers": 24,
    "num_key_value_heads": 8,
    "vocab_size": 128000,
    "max_position_embeddings": 4096,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-5,
    "head_dim": 64,
    "torch_dtype": "float16",
}

_PSPKV_ENV_VARS = (
    "PSPKV_PRECISION",
    "PSPKV_FORMAT",
    "PSPKV_STORAGE",
    "PSPKV_CONFIG",
    "PSPKV_AVG_BYTES",
    "PSPKV_ADAPTIVE_PRECISION",
    "PSPKV_ADAPTIVE_E",
    "PSPKV_TC_NUM_SPLITS",
    "VIRTHUB_CONFIG",
)


def _write_config_json(path) -> None:
    path = os.fspath(path)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(_MODEL_CONFIG_JSON, f)


def _make_vllm_config(tmp_path, **kwargs) -> VllmConfig:
    _write_config_json(tmp_path)
    model_config = ModelConfig(
        model=os.fspath(tmp_path),
        tokenizer=os.fspath(tmp_path),
        skip_tokenizer_init=True,
        dtype="float16",
        max_model_len=512,
        seed=0,
    )
    return VllmConfig(model_config=model_config, **kwargs)


def _make_state(tmp_path, monkeypatch, **kwargs) -> PSPKVState:
    return PSPKVState(
        _make_vllm_config(tmp_path), torch.device("cpu"), 4096, **kwargs
    )


@pytest.fixture()
def clean_pspkv_env(monkeypatch):
    """Remove every PSP-KV variable so each test sees only what it sets."""
    for name in _PSPKV_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# Pure config-resolution functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (0, 0),
        ("0", 0),
        ("lossless", 0),
        ("fp16", 0),
        ("bf16", 0),
        (1, 1),
        ("1", 1),
        ("e4m3", 1),
        (2, 2),
        ("2", 2),
        ("e5m2", 2),
        (3, 3),
        ("3", 3),
        ("fp4", 3),
        ("int4", 3),
        ("e2m1", 3),
        ("nvfp4", 3),
        (4, 4),
        ("4", 4),
        ("int8", 4),
        ("w8a8", 4),
        ("anything-else", 1),  # unknown strings default to e4m3
        (99, 4),  # ints are clamped to [0, 4]
        (-1, 0),
    ],
)
def test_inner_precision_to_code(spec, expected):
    assert _inner_precision_to_code(spec) == expected


def test_read_format_generation_env_wins(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "2")
    assert _read_psp_kv_format_generation() == 2


def test_read_format_generation_from_pspkv_toml(clean_pspkv_env, tmp_path):
    toml = tmp_path / "pspkv.toml"
    toml.write_text("[format]\ngeneration = 1\n")
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(toml))
    assert _read_psp_kv_format_generation() == 1


def test_read_format_generation_legacy_virthub_toml(clean_pspkv_env, tmp_path):
    legacy = tmp_path / "virthub.toml"
    legacy.write_text("[precision]\nformat_generation = 0\n")
    clean_pspkv_env.setenv("VIRTHUB_CONFIG", str(legacy))
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(tmp_path / "missing.toml"))
    assert _read_psp_kv_format_generation() == 0


def test_read_format_generation_default(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(tmp_path / "missing.toml"))
    clean_pspkv_env.setenv("VIRTHUB_CONFIG", str(tmp_path / "missing.toml"))
    assert _read_psp_kv_format_generation() == 1


@pytest.mark.parametrize("generation", [0, 2])
def test_check_format_generation_rejects_legacy(clean_pspkv_env, generation):
    with pytest.raises(ValueError, match="token-major"):
        _check_psp_kv_format_generation(generation)


def test_check_format_generation_accepts_enhanced(clean_pspkv_env):
    assert _check_psp_kv_format_generation(1) == 1


@pytest.mark.parametrize("generation", [3, -1])
def test_check_format_generation_rejects_unknown(clean_pspkv_env, generation):
    with pytest.raises(ValueError, match="not supported"):
        _check_psp_kv_format_generation(generation)


def test_read_precision_env_wins(clean_pspkv_env):
    clean_pspkv_env.setenv("PSPKV_PRECISION", "e5m2")
    assert _read_psp_kv_precision() == 2


def test_read_precision_from_toml(clean_pspkv_env, tmp_path):
    toml = tmp_path / "pspkv.toml"
    toml.write_text("[precision]\ninner_precision = \"fp4\"\n")
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(toml))
    assert _read_psp_kv_precision() == 3


def test_read_precision_fp8_format_alias(clean_pspkv_env, tmp_path):
    toml = tmp_path / "pspkv.toml"
    toml.write_text("[precision]\nfp8_format = \"e5m2\"\n")
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(toml))
    assert _read_psp_kv_precision() == 2


def test_read_precision_default(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(tmp_path / "missing.toml"))
    assert _read_psp_kv_precision() == 1  # e4m3


@pytest.mark.parametrize(("mode", "expected"), [("fixed", "fixed"), ("variable", "variable")])
def test_read_storage_mode_from_env(clean_pspkv_env, mode, expected):
    clean_pspkv_env.setenv("PSPKV_STORAGE", mode)
    assert _read_psp_kv_storage_mode() == expected


def test_read_storage_mode_from_toml(clean_pspkv_env, tmp_path):
    toml = tmp_path / "pspkv.toml"
    toml.write_text("[storage]\nmode = \"variable\"\n")
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(toml))
    assert _read_psp_kv_storage_mode() == "variable"


def test_read_storage_mode_invalid_falls_back_to_fixed(clean_pspkv_env, tmp_path):
    toml = tmp_path / "pspkv.toml"
    toml.write_text("[storage]\nmode = \"fancy\"\n")
    clean_pspkv_env.setenv("PSPKV_CONFIG", str(toml))
    assert _read_psp_kv_storage_mode() == "fixed"


def test_psp_kv_block_size_reads_env(clean_pspkv_env):
    clean_pspkv_env.setenv("PSP_KV_BLOCK_SIZE", "64")
    assert psp_kv_block_size() == 64


def test_fmt_bytes_mapping():
    assert _FMT_BYTES == {0: None, 1: 1.0, 2: 1.0, 3: 0.5, 4: 1.0}


# ---------------------------------------------------------------------------
# PSPKVState: geometry, adaptive reservations, and fail-closed rejections
# ---------------------------------------------------------------------------


def test_state_default_int8_geometry(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "int8")
    state = _make_state(tmp_path, clean_pspkv_env)
    assert state.precision_default == 4
    assert (state.psp_kv_default_k, state.psp_kv_default_v) == (4, 4)
    assert (state.geom_k_bytes, state.geom_v_bytes) == (1.0, 1.0)
    assert state.psp_kv_avg_bytes == 1.0
    assert os.environ.get("PSPKV_AVG_BYTES") == "1.0"


def test_state_e4m3_geometry(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "e4m3")
    state = _make_state(tmp_path, clean_pspkv_env)
    assert state.precision_default == 1
    assert (state.psp_kv_default_k, state.psp_kv_default_v) == (1, 1)
    assert state.psp_kv_avg_bytes == 1.0


def test_state_fp4_geometry(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "fp4")
    state = _make_state(tmp_path, clean_pspkv_env)
    assert state.precision_default == 3
    assert (state.psp_kv_default_k, state.psp_kv_default_v) == (3, 3)
    assert state.psp_kv_avg_bytes == 0.5


def test_state_adaptive_tight_tolerance_reserves_fp8_k(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_ADAPTIVE_PRECISION", "1")
    clean_pspkv_env.setenv("PSPKV_ADAPTIVE_E", "0.01")  # E < 0.5
    state = _make_state(tmp_path, clean_pspkv_env)
    assert (state.psp_kv_default_k, state.psp_kv_default_v) == (1, 3)
    assert state.psp_kv_k_cap_fmt == 1
    assert (state.geom_k_bytes, state.geom_v_bytes) == (1.0, 0.5)
    assert state.psp_kv_avg_bytes == 0.75
    assert os.environ.get("PSPKV_AVG_BYTES") == "0.75"


def test_state_adaptive_loose_tolerance_reserves_fp4_k(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_ADAPTIVE_PRECISION", "1")
    clean_pspkv_env.setenv("PSPKV_ADAPTIVE_E", "0.7")  # E >= 0.5
    state = _make_state(tmp_path, clean_pspkv_env)
    assert (state.psp_kv_default_k, state.psp_kv_default_v) == (3, 3)
    assert state.psp_kv_k_cap_fmt == 3
    assert (state.geom_k_bytes, state.geom_v_bytes) == (0.5, 0.5)
    assert state.psp_kv_avg_bytes == 0.5


def test_state_explicit_avg_bytes_wins(clean_pspkv_env, tmp_path):
    from vllm.v1.kv_cache_interface import _psp_kv_avg_bytes

    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "int8")
    clean_pspkv_env.setenv("PSPKV_AVG_BYTES", "0.25")
    state = _make_state(tmp_path, clean_pspkv_env)
    # The state attribute tracks the geometry; the explicit env value is not
    # overwritten and still wins for the cache-spec budget.
    assert state.psp_kv_avg_bytes == 1.0
    assert os.environ.get("PSPKV_AVG_BYTES") == "0.25"
    assert _psp_kv_avg_bytes(torch.float16) == 0.25


def test_state_rejects_lossless_default(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "lossless")
    with pytest.raises(ValueError, match="lossless"):
        _make_state(tmp_path, clean_pspkv_env)


@pytest.mark.parametrize(("generation", "name"), [(0, "Basic"), (2, "BT-KV")])
def test_state_rejects_unsupported_format_generation(
    clean_pspkv_env, tmp_path, generation, name
):
    clean_pspkv_env.setenv("PSPKV_FORMAT", str(generation))
    with pytest.raises(ValueError, match=name):
        _make_state(tmp_path, clean_pspkv_env)


def test_state_carries_model_geometry(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "int8")
    state = _make_state(tmp_path, clean_pspkv_env)
    assert state.num_kv_heads == 8
    assert state.num_layers == 24
    assert state.head_size == 64
    assert state.dtype == torch.float16


def test_refresh_dispatch_flags_detects_mixed_k(clean_pspkv_env, tmp_path):
    """Any fp4 K group flips precision_k_mixed and blanks the uniform flags."""
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "e4m3")
    state = _make_state(tmp_path, clean_pspkv_env)
    # Per-layer tables: [num_layers, num_blocks] and [L, blocks, kv, groups].
    state.precision_cpu = torch.full((2, 4), 13, dtype=torch.uint8)
    # Uniform per-group table (all fp8): uniform fast paths stay eligible.
    state.k_fmt_cpu = torch.full((2, 4, 8, 4), 1, dtype=torch.uint8)
    state._refresh_dispatch_flags()
    assert state.precision_k_mixed is False
    assert state.precision_fp8_fmt == 1
    # One fp4 group anywhere: mixed, and the uniform TC flags must be off.
    state.k_fmt_cpu[0, 0, 0, 1] = 3
    state._refresh_dispatch_flags()
    assert state.precision_k_mixed is True
    assert state.precision_fp8_fmt == 0
    assert state.precision_int_fmt == 0
    assert state.precision_k_fmt == 0


def test_state_manual_split_count_is_respected(clean_pspkv_env, tmp_path):
    clean_pspkv_env.setenv("PSPKV_FORMAT", "1")
    clean_pspkv_env.setenv("PSPKV_PRECISION", "int8")
    clean_pspkv_env.setenv("PSPKV_TC_NUM_SPLITS", "8")
    state = _make_state(tmp_path, clean_pspkv_env)
    assert state._manual_num_splits is True
    assert os.environ.get("PSPKV_TC_NUM_SPLITS") == "8"
