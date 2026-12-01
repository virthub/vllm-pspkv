# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Finite E2M1 codec, explicitly distinct from the historical CUDA helper.

E2M1's eight finite magnitudes are 0, .5, 1, 1.5, 2, 3, 4, 6. Encoding uses
round-to-nearest-even and finite saturation. NaNs map to positive zero.
This does not reinterpret existing legacy cache bytes.
"""

import torch


def decode_finite_e2m1(codes):
    table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=codes.device,
    )
    magnitude = table[(codes & 7).long()]
    return torch.where((codes & 8) != 0, -magnitude, magnitude)


def encode_finite_e2m1(values):
    real = values.float()
    magnitude = real.abs()
    result = torch.zeros_like(real, dtype=torch.uint8)
    for index, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        upper = (magnitude > midpoint) | ((magnitude == midpoint) & bool(index & 1))
        result = torch.where(upper, index + 1, result)
    sign = torch.signbit(real).to(torch.uint8) * 8
    sign = torch.where(real.isnan(), 0, sign)
    return result | sign


def channel_scales(key, value, center):
    """Calibrate independent K/V channels; the caller handles residual windows."""
    residual = key.float() - center if center is not None else key.float()
    k_scale = residual.abs().amax(dim=0).clamp_min(1e-7) / 6
    v_scale = value.abs().amax(dim=0).float().clamp_min(1e-7) / 6
    return k_scale, v_scale
