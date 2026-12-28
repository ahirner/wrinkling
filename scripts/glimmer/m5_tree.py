"""Chronological attention for Glimmer's 16-token verification trees on M5 Pro."""

from pathlib import Path

import mlx.core as mx
import numpy as np


_partial = mx.fast.metal_kernel(
    name="glimmer_tree_attention",
    input_names=["q", "k", "v", "paths"],
    output_names=["partial", "stats"],
    header="""
    #include <metal_stdlib>
    #include <metal_tensor>
    #include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
    using namespace metal;
    using namespace mpp::tensor_ops;
    """,
    source=Path(__file__).with_suffix(".metal").read_text(),
    ensure_row_contiguous=False,
)
_reduce = mx.fast.metal_kernel(
    name="glimmer_tree_reduce",
    input_names=["partial", "stats"],
    output_names=["out"],
    source=Path(__file__).with_name("m5_tree_reduce.metal").read_text(),
)


def branch_paths(ancestors):
    # Parents precede children. A stable partition puts the path in depth order.
    slots = np.argsort(~ancestors, axis=1, kind="stable")
    counts = ancestors.sum(axis=1, keepdims=True)
    return mx.array(np.concatenate([counts, slots], axis=1), dtype=mx.uint32)


def tree_attention(q, k, v, *, cache, scale, mask):
    if not (
        q.shape == (1, 32, 16, 128)
        and k.shape == v.shape == (1, 2, k.shape[2], 128)
        and k.shape[2] >= 16
        and q.dtype == k.dtype == v.dtype == mx.bfloat16
        and mask.shape == (16, 17) and mask.dtype == mx.uint32
        and scale == 128 ** -0.5
    ):
        raise ValueError("M5 tree attention requires 16 Glimmer queries and their packed branch paths")
    window = getattr(cache, "max_size", None)
    parts = 8 if window else 16
    partials = _partial(
        inputs=[q, k, v, mask],
        template=[("WINDOW", window or 131072), ("PARTS", parts)],
        grid=(parts * 32, 32, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(512, parts, 128), (512, parts, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _reduce(
        inputs=partials,
        template=[("PARTS", parts)],
        grid=(512 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[mx.bfloat16],
    )[0]
