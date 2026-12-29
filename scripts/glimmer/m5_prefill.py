"""Experimental groupwise INT8 prefill for the M5 Pro Glimmer tree worker."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


_quantize = mx.fast.metal_kernel(
    name="glimmer_quantize",
    input_names=["x"],
    output_names=["packed", "scales", "sums"],
    source=Path(__file__).with_name("m5_quantize.metal").read_text(),
)

# The MLX conversion refits each 256-weight group as four 64-weight groups.
# Average their affine parameters and center the unsigned INT4 codes at 8.
_combine = mx.fast.metal_kernel(
    name="glimmer_combine",
    input_names=["scales", "biases"],
    output_names=["combined", "centered"],
    source="""
        int i = thread_position_in_grid.x;
        int j = (i % G) * N + i / G;
        float4 s = float4(((device const bfloat4*)scales)[i]);
        float4 b = float4(((device const bfloat4*)biases)[i]);
        float scale = dot(s, float4(.25f));
        combined[j] = half(scale);
        centered[j] = half(dot(b, float4(.25f)) + 8.f * scale);
    """,
)

_matmul = mx.fast.metal_kernel(
    name="glimmer_prefill",
    input_names=["input", "packed", "gains", "sums", "weight", "scales", "biases"],
    output_names=["out"],
    header="""
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    """,
    source=Path(__file__).with_suffix(".metal").read_text(),
)


class PrefillLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        n, words = linear.weight.shape
        if not (linear.mode == "affine" and linear.bits == 4 and linear.group_size == 64
                and "bias" not in linear and linear.weight.dtype == mx.uint32
                and n % 64 == 0 and words % 32 == 0
                and linear.scales.shape == linear.biases.shape == (n, words // 8)
                and linear.scales.dtype == linear.biases.dtype == mx.bfloat16):
            raise ValueError("INT8 prefill needs Glimmer's affine INT4 weights with BF16 parameters")
        self.linear = linear

    def __call__(self, x):
        if x.shape[-2] < 128:
            return self.linear(x)
        batch, length, k = x.shape
        layer = self.linear
        n, words = layer.weight.shape
        if batch != 1 or k != words * 8 or x.dtype != mx.bfloat16:
            raise ValueError("INT8 prefill requires one BF16 sequence matching the projection width")

        rows = (length + 63) // 64 * 64
        groups = k // 256
        activations = _quantize(
            inputs=[x], template=[("K", k)],
            grid=((groups + 7) // 8 * 256, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, k), (groups, rows), (groups, rows)],
            output_dtypes=[mx.int8, mx.float32, mx.int16],
        )
        params = _combine(
            inputs=[layer.scales, layer.biases], template=[("N", n), ("G", groups)],
            grid=(n * groups, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(groups, n)] * 2, output_dtypes=[mx.float16] * 2,
        )
        return _matmul(
            inputs=[x, *activations, layer.weight, *params], template=[("N", n), ("K", k)],
            grid=(2 * n, rows // 64, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, length, n)], output_dtypes=[mx.bfloat16],
        )[0]


def enable_int8_prefill(body):
    for layer in body.layers:
        mlp = layer.mlp
        mlp.gate_proj = PrefillLinear(mlp.gate_proj)
        mlp.up_proj = PrefillLinear(mlp.up_proj)
        mlp.down_proj = PrefillLinear(mlp.down_proj)
        attention = layer.self_attn
        attention.q_proj = PrefillLinear(attention.q_proj)
        attention.gate_proj = PrefillLinear(attention.gate_proj)
        attention.o_proj = PrefillLinear(attention.o_proj)
