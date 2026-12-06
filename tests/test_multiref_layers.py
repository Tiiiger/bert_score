import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from bert_score import BERTScorer, score


@pytest.mark.parametrize("use_scorer", [False, True])
@pytest.mark.parametrize("all_layers", [False, True])
def test_multireference_scores_match_pairwise_maxima(tmp_path, all_layers, use_scorer):
    (tmp_path / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\n")
    BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    config = BertConfig(vocab_size=8, hidden_size=8, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=16)
    BertModel(config).save_pretrained(tmp_path)
    options = dict(model_type=str(tmp_path), num_layers=1, all_layers=all_layers, device="cpu")
    if use_scorer:
        compute = BERTScorer(**options).score
    else:
        from functools import partial
        compute = partial(score, **options)

    pairs = compute(["a", "a", "a", "b"], ["b", "a", "c", "a"])
    grouped = compute(["a", "b"], [["b", "a", "c"], ["a"]])
    for individual, actual in zip(pairs, grouped):
        expected = torch.stack([individual[..., :3].max(dim=-1)[0], individual[..., 3]], dim=-1)
        torch.testing.assert_close(actual, expected)
