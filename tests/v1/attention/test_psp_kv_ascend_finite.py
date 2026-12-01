# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.v1.attention.backends.psp_kv_ascend_finite import (
    channel_scales,
    decode_finite_e2m1,
    encode_finite_e2m1,
)
from vllm.v1.attention.backends.psp_kv_ascend_reference import decode_e2m1


def test_all_finite_codes_and_signed_zero():
    codes = torch.arange(16, dtype=torch.uint8)
    values = decode_finite_e2m1(codes)
    assert values.isfinite().all()
    torch.testing.assert_close(encode_finite_e2m1(values), codes)
    assert torch.signbit(values[8])
    # Historical byte interpretation remains available for existing caches.
    assert decode_e2m1(torch.tensor([6, 7], dtype=torch.uint8)).isinf().all()
    torch.testing.assert_close(values[6:8], torch.tensor([4.0, 6.0]))


def test_midpoints_round_to_even_and_saturate():
    values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 1000.0])
    expected = torch.tensor([0, 2, 2, 4, 4, 6, 6, 7], dtype=torch.uint8)
    torch.testing.assert_close(encode_finite_e2m1(values), expected)
    torch.testing.assert_close(encode_finite_e2m1(-values), expected | 8)


def test_all_bf16_values_against_nearest_even_oracle():
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    values = values.view(torch.bfloat16).float()
    mask = values.isfinite()
    real = values[mask]
    levels = decode_finite_e2m1(torch.arange(8, dtype=torch.uint8))
    distances = (real.abs()[:, None] - levels).abs()
    # Examine even codes first so exact midpoint ties select an even code.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    expected = order[distances[:, order].argmin(-1)].to(torch.uint8)
    # Very large FP32 values lose the small distance differences; saturation
    # is defined explicitly instead of relying on those rounded distances.
    expected[real.abs() > 6] = 7
    expected |= torch.signbit(real).to(torch.uint8) * 8
    torch.testing.assert_close(encode_finite_e2m1(real), expected)


def test_nonfinite_policy():
    values = torch.tensor([float("inf"), -float("inf"), float("nan")])
    torch.testing.assert_close(
        encode_finite_e2m1(values), torch.tensor([7, 15, 0], dtype=torch.uint8)
    )


def test_zero_channels_do_not_produce_invalid_scale():
    key = torch.zeros(128, 4, 128, dtype=torch.bfloat16)
    sk, sv = channel_scales(key, key, key[0].float())
    assert sk.isfinite().all() and sv.isfinite().all()
    assert (sk > 0).all() and (sv > 0).all()
