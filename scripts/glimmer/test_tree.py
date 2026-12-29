import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("mlx_vlm"), "requires the glimmer-tree environment")
class TreeTest(unittest.TestCase):
    def test_prompt_projection_keeps_the_last_window_in_order_across_a_followup(self):
        import mlx.core as mx
        import numpy as np

        from tree_runtime import ANEProjector, TreeGlimmer

        def prefill(ids, images, *, last, capture):
            rows = mx.array(ids)[None, :, None]
            return rows[0, -1, 0], [rows, rows + 1] if capture else []

        projector = ANEProjector.__new__(ANEProjector)
        projector.output = SimpleNamespace(np=np.zeros((1, 1, 1, 16), dtype=np.float16))
        sizes = []

        def project(early, last):
            sizes.append(last.shape[1])
            projector.output.np[0, 0, 0, :last.shape[1]] = early[0, :, 0] + last[0, :, 0]

        projector.run = project
        session = TreeGlimmer.__new__(TreeGlimmer)
        session.model = SimpleNamespace(prefill=prefill, projector=projector)
        session.cache_prefix = False
        session.pending = None
        session._project = lambda x: x.sum(axis=-1, keepdims=True).astype(mx.bfloat16)
        ids = [i % 120 for i in range(3332)]
        window = 2047
        with patch.dict("sys.modules", ane_spec=SimpleNamespace(DWIN=window)):
            for start, end in ((0, 3300), (3300, len(ids))):
                session._append(ids[start:end], {}, lambda: None)
                self.assertEqual(session.pending[0, :, 0].tolist(), [2 * i + 1 for i in ids[end - window:end]])
        self.assertEqual(sum(sizes), window - (3300 % 512))

    def test_text_checkpoint_survives_compaction_and_reencodes_changed_images(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import BufferedRotatingKVCache, KVCache

        from tree_runtime import TreeGlimmer

        def reset():
            model.pos = 0
            model.cache = [KVCache(), BufferedRotatingKVCache(2048, buffer_size=512)]

        def prefill(ids, images, *, last, capture):
            rows = mx.array(ids)[None, :, None]
            for layer in model.cache:
                layer.update_and_fetch(rows[:, None], -rows[:, None])
            model.pos = model.cache[0].offset
            return rows[0, -1, 0], [rows] if capture else []

        projector = SimpleNamespace(prefill=lambda rows: rows)
        model = SimpleNamespace(reset=reset, prefill=prefill, projector=projector)
        session = TreeGlimmer.__new__(TreeGlimmer)
        session.model, session.target = model, None
        session.cache_prefix = True
        session.drafter = SimpleNamespace(make_cache=lambda: [SimpleNamespace()])
        session._project = lambda rows: rows.astype(mx.bfloat16)
        session._embed_images = Mock(return_value=[])
        session.reset()

        def prompt(ids, images, name="local"):
            key = (name, tuple(images))
            with patch.dict("sys.modules", ane_spec=SimpleNamespace(DWIN=2047)):
                _, reused, _ = session._prefill(ids, images, key, lambda: None)
            session.prefix, session.session = ids, key
            return reused

        header = [i % 120 for i in range(512)]
        long = header + [11] * 2800
        self.assertEqual(prompt(long, {(540, b"a"): None}), 0)
        self.assertGreater(model.cache[1].start_position, 0)
        for token in (12, 13):
            ids = header + [token] * 128
            image = {(512, bytes([token])): None}
            self.assertEqual(prompt(ids, image), 512)
            session._embed_images.assert_called_with(None, image)
            self.assertEqual(session.cache[0].offset, 0)
            self.assertEqual(session.pending[0, :, 0].tolist(), ids)
            for layer in model.cache:
                self.assertEqual(layer.offset, len(ids))
                self.assertEqual(layer.state[0][0, 0, :, 0].tolist(), ids)
            session._embed_images.reset_mock()
            self.assertEqual(prompt(ids + [1], image), len(ids))
            session._embed_images.assert_not_called()
        self.assertEqual(prompt(ids, image, "other"), 0)
        self.assertEqual(prompt(ids, {(511, b"b"): None}, "other"), 0)
        self.assertIsNone(session.checkpoint)
        self.assertEqual(prompt(ids, {}), 0)
        self.assertEqual(prompt(ids[:-1], {}), 0)
        self.assertIsNone(session.checkpoint)

    def test_draft_queries_use_their_own_window_across_ring_wraps(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import RotatingKVCache
        from mlx_vlm.speculative.drafters.qwen3_dflash.config import DFlashConfig
        from mlx_vlm.speculative.drafters.qwen3_dflash.dflash import DFlashAttention

        config = DFlashConfig(hidden_size=64, head_dim=64, num_attention_heads=1, num_key_value_heads=1,
                              layer_types=["sliding_attention"], sliding_window=8, is_causal=False)
        layer = DFlashAttention(config, 0)
        layer.q_proj.weight = layer.k_proj.weight = mx.zeros((64, 64))
        layer.v_proj.weight = layer.o_proj.weight = mx.eye(64)
        draft = mx.zeros((1, 4, 64))
        for projected in (False, True):
            cache = RotatingKVCache(max_size=7)
            for end in (7, 8, 9, 13):
                values = mx.arange(cache.offset + 1, end + 1, dtype=mx.float32)
                history = mx.broadcast_to(values[None, :, None], (1, values.size, 64))
                kv = (mx.zeros_like(history), history) if projected else None
                result = layer(draft, history, lambda x, offset: x, cache, kv)
                # With zero queries, attention averages the visible history and all four draft rows.
                expected = [sum(range(end - 6 + i, end + 1)) / (11 - i) for i in range(4)]
                self.assertTrue(mx.allclose(result[0, :, 0], mx.array(expected)).item(), (projected, end))

    def test_committed_branch_matches_sequential_cache_after_compaction(self):
        import mlx.core as mx
        import numpy as np
        from mlx_vlm.models.muse_glimmer import LanguageModel, TextConfig

        from tree_runtime import MLXVerifier

        mx.random.seed(42)
        config = TextConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=1, head_dim=32, sliding_window=32)
        target = SimpleNamespace(language_model=LanguageModel(config))
        projector = Mock()
        tree = MLXVerifier(target, [1, 3], projector)
        reference = MLXVerifier(target, [1, 3], projector)
        for verifier in (tree, reference):
            verifier.prefill([13, 17] * 256, last=False)
            verifier.prefill([11] * 23)

        parents = [-1, 0, 0, 1, 2, 1, 5, 6, 4, 8, 1, 8, 11, 6, 11, 14]
        tokens = list(range(20, 36))
        ancestors = np.eye(len(tokens), dtype=bool)
        for i, parent in enumerate(parents[1:], 1):
            ancestors[i] |= ancestors[parent]
        path = np.flatnonzero(ancestors[-1]).tolist()
        with patch.object(mx.metal, "is_nax_available", return_value=False):
            predictions = tree.verify(tokens, ancestors.sum(axis=1) - 1, ancestors)
        early, last = projector.run.call_args.args
        history = mx.concatenate([early, last], axis=-1)[:, path]
        self.assertIs(tree.commit(len(tokens), path), projector.select.return_value)
        projector.select.assert_called_once_with(path)
        self.assertGreater(tree.sliding.start_position, 0)
        # Narrower calls can select a different kernel.
        padding = len(tokens) - len(path)
        sequence = [tokens[i] for i in path] + [0] * padding
        ref = target.language_model(mx.array([sequence]), cache=reference.cache, capture_layer_ids=[1, 3])
        features = mx.concatenate(ref.hidden_states, axis=-1)[:, :len(path)]
        expected = mx.argmax(ref.logits[0, :len(path)], axis=-1).tolist()
        for layer in reference.cache:
            layer.trim(padding)
        self.assertEqual(tree.pos, reference.pos)
        self.assertEqual([predictions[i] for i in path], expected)
        self.assertTrue(mx.allclose(history, features.astype(mx.float16), atol=1e-4).item())
        for verifier in (tree, reference):
            verifier.prefill([19])
        for actual, expected in zip(tree.cache, reference.cache):
            for a, b in zip(actual.state, expected.state):
                self.assertTrue(mx.allclose(a[:, :, -32:], b[:, :, -32:], atol=1e-4).item())

    def test_all_top_tokens_can_come_from_one_shard(self):
        import mlx.core as mx
        from tree_runtime import top_candidates

        for size in (2048, 202048):
            logits = mx.arange(size, dtype=mx.float32).reshape(1, -1)
            scores = mx.concatenate([logits, -logits], axis=0)
            indices = top_candidates(scores, 16)
            actual = mx.take_along_axis(scores, indices, axis=1)
            self.assertTrue(mx.array_equal(mx.sort(actual), mx.sort(scores)[:, -16:]).item())
