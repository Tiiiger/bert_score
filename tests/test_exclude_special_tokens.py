import sys

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizer

from bert_score import BERTScorer, score
from bert_score_cli.score import main


@pytest.fixture
def model_path(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nfox\nblue\n")
    BertTokenizer(vocab_file=str(vocab), model_max_length=512).save_pretrained(tmp_path)
    config = BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        BertModel(config).save_pretrained(tmp_path)
    return str(tmp_path)


@pytest.mark.parametrize("fast", [False, True])
def test_matching(model_path, fast):
    kwargs = dict(model_type=model_path, num_layers=1, device="cpu",
                  use_fast_tokenizer=fast)
    cands = ["red", "fox", "", "red fox", ""]
    refs = ["blue", "fox", "red", "", ""]
    _, original = score(cands, refs, return_hash=True, **kwargs)
    kwargs["exclude_special_tokens"] = True
    scorer = BERTScorer(**kwargs)
    values, key = score(cands, refs, return_hash=True, **kwargs)
    assert key == original + "_no_cls_sep" == scorer.hash
    ids = torch.tensor([[2, 5, 3], [2, 7, 3]])
    with torch.no_grad():
        vectors = BertModel.from_pretrained(model_path)(ids)[0][:, 1]
    expected = torch.nn.functional.cosine_similarity(vectors[:1], vectors[1:])
    for actual, singleton in zip(values, scorer.score(cands, refs, batch_size=1)):
        torch.testing.assert_close(actual, singleton)
        torch.testing.assert_close(actual[:1], expected)
        torch.testing.assert_close(actual[1:], torch.tensor([1., 0., 0., 0.]))
    for value in scorer.score(["red"], [["blue", "red"]]):
        torch.testing.assert_close(value, torch.ones(1))


def test_cli(model_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["bert-score", "--model", model_path,
                        "-l", "1", "--cand", "fox", "--ref", "fox",
                        "--exclude_special_tokens"])
    main()
    output = capsys.readouterr().out
    assert "_no_cls_sep" in output and "1.000" in output


def test_incompatible_baseline():
    kwargs = dict(lang="en", exclude_special_tokens=True, rescale_with_baseline=True)
    with pytest.raises(ValueError, match="Rescaling"):
        BERTScorer(**kwargs)
    with pytest.raises(ValueError, match="Rescaling"):
        score(["a"], ["b"], **kwargs)
