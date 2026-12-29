import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from ane_runtime import Glimmer, verified_path


class ANETest(unittest.TestCase):
    def test_verifier_follows_only_the_matching_branch_up_to_the_first_stop(self):
        tokens = [9, 3, 5, 6, 6, 8, 7]
        parents = [-1, 0, 0, 1, 2, 4, 5]
        predictions = [5, 6, 6, 7, 8, 7, 9]
        self.assertEqual(verified_path(tokens, parents, predictions, 6, {8}), [0, 2, 4])
        self.assertEqual(verified_path(tokens, parents, predictions, 2, {8}), [0, 2])

    def test_last_token_fits_when_a_draft_tree_would_exceed_the_window(self):
        engine = Glimmer.__new__(Glimmer)
        engine.context = 131072
        engine.drafter = SimpleNamespace(config=SimpleNamespace(block_size=16))
        engine.model = Mock(pos=engine.context - 2)
        engine.model.step.return_value = [17]
        self.assertEqual(engine._verify(9, 1), [17])
        engine.model.step.assert_called_once_with([9], argmax=True)
        engine.model.features.assert_called_once_with(1)

    def test_replay_excludes_eot_and_the_last_uncommitted_prediction(self):
        engine = Glimmer.__new__(Glimmer)
        engine.context, engine.bos, engine.eos = 8, 0, {3}
        tokenizer = Tokenizer(WordLevel({"<bos>": 0, "a": 1, "b": 2, "<eot>": 3}))
        engine.processor = SimpleNamespace(tokenizer=SimpleNamespace(backend_tokenizer=tokenizer))
        engine._prefill = Mock(return_value=(1, 0, 0))
        engine._verify = Mock(side_effect=lambda _, remaining: [2, 3][:remaining])
        request = dict(prompt_segments=[{"ids": [1]}], max_new_tokens=8, stop=[])
        output = []
        overflow = engine.generate(request, Event(), output.append)
        self.assertEqual(overflow["code"], "context_length_exceeded")
        engine._prefill.assert_not_called()
        request["max_new_tokens_is_default"] = True
        turn = engine.generate(request, Event(), output.append)
        self.assertEqual(turn["generated_token_ids"], [1, 2])
        self.assertEqual(engine.prefix, [0, 1, 1, 2])
        self.assertEqual(turn["finish_reason"], "stop")
        request["max_new_tokens"] = 2
        capped = engine.generate(request, Event(), output.append)
        self.assertEqual(capped["generated_token_ids"], [1, 2])
        self.assertEqual(engine.prefix, [0, 1, 1])
        self.assertEqual(capped["finish_reason"], "length")
