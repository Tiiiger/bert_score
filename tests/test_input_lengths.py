import unittest
from unittest.mock import patch

from bert_score import BERTScorer, score


class TestInputLengths(unittest.TestCase):
    def test_mismatched_lengths(self):
        with patch("bert_score.scorer.get_tokenizer"), patch("bert_score.scorer.get_model"):
            scorer = BERTScorer(lang="en", device="cpu")

        for cands, refs in [
            (["cat", "dog"], [["cat"]]),
            (["cat"], [["cat"], ["dog"]]),
            (["cat", "dog"], ["cat"]),
            (["cat"], ["cat", "dog"]),
            ([], [["cat"]]),
            (["cat"], []),
        ]:
            for fn in (score, scorer.score):
                with self.subTest(fn=fn.__qualname__, cands=cands, refs=refs):
                    with self.assertRaisesRegex(
                        AssertionError, "Different number of candidates and references"
                    ):
                        fn(cands, refs)
