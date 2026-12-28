import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(find_spec("mlx") and find_spec("numpy"), "requires MLX and NumPy")
class M5Test(unittest.TestCase):
    def test_packed_words_match_unsigned_dot_products_for_each_split(self):
        import mlx.core as mx
        import numpy as np

        if mx.device_info().get("device_name") != "Apple M5 Pro":
            self.skipTest("M5 Pro kernel")

        n, groups = 64, 6
        k = groups * 256
        rng = np.random.default_rng(42)
        x = rng.integers(-127, 128, (16, k), dtype=np.int8)
        weights = rng.integers(16, size=(n, k), dtype=np.uint8)
        packed = (weights[:, ::2] | (weights[:, 1::2] << 4)).view(np.uint32)
        sums = x.reshape(16, groups, 256).sum(axis=-1, dtype=np.float32)
        scales = rng.uniform(0, 0.1, (groups, n)).astype(np.float16)
        offsets = rng.uniform(-9, -7, (groups, n)).astype(np.float16)
        row_scales = rng.uniform(0, 0.1, 16).astype(np.float16)
        source = Path(__file__).with_name("m5_projection.metal").read_text()

        for splits in (1, 2, 3):
            with self.subTest(splits=splits):
                expected = np.zeros((splits, 16, n), dtype=np.float32)
                for g in range(groups):
                    block = slice(g * 256, (g + 1) * 256)
                    dot = x[:, block].astype(np.int32) @ weights[:, block].astype(np.int32).T
                    corrected = dot.astype(np.float32) + sums[:, g, None] * offsets[g]
                    expected[g // (groups // splits)] += corrected * scales[g]

                inputs = dict(wpt=packed, xq=x, off=offsets, xsq=sums, sc=scales)
                ref = mx.array(expected)
                if splits == 1:
                    inputs["sx"] = row_scales
                    ref = mx.array(expected[0] * row_scales[:, None]).astype(mx.bfloat16)
                kernel = mx.fast.metal_kernel(
                    name=f"project_{splits}", input_names=list(inputs), output_names=["out" if splits == 1 else "part"],
                    source=source, header=f"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace mpp::tensor_ops;
#define N {n}
#define K {k}
#define SPLITS {splits}
""",
                )
                actual, = kernel(inputs=[mx.array(v) for v in inputs.values()], output_shapes=[ref.shape],
                                 output_dtypes=[ref.dtype], grid=(2 * n, splits, 1), threadgroup=(32, 1, 1))
                self.assertTrue(mx.array_equal(actual, ref).item())

    def test_attention_ignores_siblings_and_the_previous_verification_boundary(self):
        import mlx.core as mx
        import numpy as np

        if mx.device_info().get("device_name") != "Apple M5 Pro":
            self.skipTest("M5 Pro kernel")

        from m5_tree import branch_paths, tree_attention

        mx.random.seed(42)
        prefix = 2137
        q = mx.random.normal((1, 16, 32, 128), dtype=mx.bfloat16).transpose(0, 2, 1, 3)
        k, v = [mx.random.normal((1, 2, prefix + 64, 128), dtype=mx.bfloat16) for _ in range(2)]
        ancestors = np.eye(16, dtype=bool)
        for i, parent in enumerate([0, 1, 1, 0, 4, 4, 6, 6, 2, 7, 10, 8, 7, 11, 3], 1):
            ancestors[i] |= ancestors[parent]
        path = np.flatnonzero(ancestors[14])
        scale = 128 ** -0.5
        for window in (None, 2048):
            with self.subTest(window=window):
                cache = SimpleNamespace(max_size=window)
                out = tree_attention(q, k[:, :, :prefix + 16], v[:, :, :prefix + 16],
                                     mask=branch_paths(ancestors), cache=cache, scale=scale)
                # The same token can instead arrive as a root, with its ancestors in the prefix.
                order = mx.array(np.r_[np.arange(prefix), prefix + path, np.arange(prefix + 16, prefix + 31)])
                keys, values = (mx.take(x, order, axis=2) for x in (k, v))
                queries = mx.roll(q, -14, axis=2)
                root = tree_attention(queries, keys, values, mask=branch_paths(np.tri(16, dtype=bool)),
                                      cache=cache, scale=scale)
                self.assertTrue(mx.array_equal(out[:, :, 14], root[:, :, 0]).item())

                # Compare the selected path with dense attention in chronological order.
                end = prefix + len(path)
                start = max(0, end - window) if window else 0
                x = np.asarray(q[0, :, 14].astype(mx.float32), dtype=np.float64).reshape(2, 16, 128)
                a, b = [np.asarray(t[0, :, start:end].astype(mx.float32), dtype=np.float64) for t in (keys, values)]
                scores = (x @ a.swapaxes(-1, -2)) * scale
                weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
                expected = ((weights / weights.sum(axis=-1, keepdims=True)) @ b).reshape(32, 128)
                actual = np.asarray(out[0, :, 14].astype(mx.float32))
                self.assertLess(np.linalg.norm(expected - actual) / np.linalg.norm(expected), 0.0025)
