"""Half-precision Metal sampling for the BasicVSR++ alignment layers."""

from __future__ import annotations

import logging
from functools import cache

import torch

logger = logging.getLogger(__name__)

# One thread handles a kernel tap at one pixel for a whole deformable group.
# The eight channels share the same flow, fractional position and mask. Write
# the sampled columns directly in the layout required by the matrix multiply.
_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void sample_columns(
    device half *columns, device const half *features, device const half *predictions,
    device const half *first_flow, device const half *second_flow,
    constant int &height, constant int &width, constant float &max_offset,
    uint3 position [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    constexpr int groups = 16, group_size = 8, taps = 9;
    constexpr int masks = groups * taps, offsets = 2 * masks;
    const int pixel = position.x, tap = position.y, batch = position.z;
    const int area = height * width, group = tap / taps, samples = grid.z * area;
    const device half *flow = (group < groups / 2 ? first_flow : second_flow) + batch * 2 * area + pixel;
    const device half *p = predictions + batch * (offsets + masks) * area + pixel;

    // Offsets are stored as (y, x) pairs. Optical flow uses the opposite order.
    half2 offset = half2(p[(2 * tap + 1) * area], p[2 * tap * area]);
    offset = half(max_offset) * half2(precise::tanh(float2(offset)));
    offset += half2(flow[0], flow[area]);
    half2 xy = half2(pixel % width + tap % 3 - 1, pixel / width + (tap % 9) / 3 - 1) + offset;
    xy = clamp(xy, half2(-1), half2(width, height));
    int2 base = int2(floor(xy));
    half2 f = xy - half2(base), inv = half2(1) - f;
    half4 weights = half4(inv.x * inv.y, f.x * inv.y, inv.x * f.y, f.x * f.y);
    half mask = half(1.0f / (1.0f + precise::exp(-float(p[(offsets + tap) * area]))));

    // Padding is zero, including when just one neighbour is outside the image.
    bool x0 = uint(base.x) < uint(width), x1 = uint(base.x + 1) < uint(width);
    bool y0 = uint(base.y) < uint(height), y1 = uint(base.y + 1) < uint(height);
    int src = (batch * groups + group) * group_size * area + base.y * width + base.x;
    int dst = (group * group_size * taps + tap % taps) * samples + batch * area + pixel;
    for (int channel = 0; channel < group_size; ++channel) {
        half a = x0 && y0 ? features[src] : 0.0h;
        half b = x1 && y0 ? features[src + 1] : 0.0h;
        half c = x0 && y1 ? features[src + width] : 0.0h;
        half d = x1 && y1 ? features[src + width + 1] : 0.0h;
        columns[dst] = mask * (a * weights.x + b * weights.y + c * weights.z + d * weights.w);
        src += area;
        dst += taps * samples;
    }
}
"""


# Avoid retrying an unsupported Metal dispatch on every frame.
_dispatch_failed = False


@cache
def _shader():
    try:
        return torch.mps.compile_shader(_SOURCE)
    except torch.OutOfMemoryError:
        raise
    except (AttributeError, RuntimeError, SyntaxError, TypeError) as e:
        logger.warning("Using torchvision because Metal alignment is unavailable (%s)", e)
        return None


def align(
    x: torch.Tensor,
    predictions: torch.Tensor,
    first_flow: torch.Tensor,
    second_flow: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    max_offset: float,
) -> torch.Tensor | None:
    """Sample the two feature maps of the standard 3x3, 16-group alignment."""
    global _dispatch_failed
    n, channels, h, w = x.shape
    # The kernel uses signed 32-bit offsets into the column buffer.
    if (
        _dispatch_failed
        or x.device.type != "mps"
        or channels != 128
        or not 0 < n * h * w * channels * 9 < 2**31
        or predictions.shape != (n, 432, h, w)
        or first_flow.shape != (n, 2, h, w)
        or second_flow.shape != first_flow.shape
        or weight.shape != (64, 128, 3, 3)
        or bias is None
        or bias.shape != (64,)
        or any(
            t.dtype != torch.float16 or t.device != x.device
            for t in (x, predictions, first_flow, second_flow, weight, bias)
        )
    ):
        return None
    shader = _shader()
    if shader is None:
        return None
    columns = x.new_empty(9 * channels, n * h * w)
    try:
        shader.sample_columns(
            columns, x.contiguous(), predictions.contiguous(), first_flow.contiguous(), second_flow.contiguous(),
            h, w, float(max_offset), threads=(h * w, 16 * 9, n),
        )
    except torch.OutOfMemoryError:
        raise
    except (AttributeError, RuntimeError, TypeError) as e:
        _dispatch_failed = True
        logger.warning("Using torchvision because Metal alignment dispatch failed (%s)", e)
        return None
    aligned = (weight.flatten(1) @ columns).view(64, n, h, w).transpose(0, 1)
    return aligned + bias[None, :, None, None]
