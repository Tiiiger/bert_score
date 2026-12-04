import pytest
import torch

from bert_score.utils import greedy_cos_idf


@pytest.mark.parametrize("all_layers", [False, True])
def test_padding_cannot_win_a_negative_cosine_match(all_layers):
    def score(padded):
        # Three real tokens (including the two special tokens) per sentence.
        hyp = torch.tensor([[[1.0, 0.0]] * 3])
        ref = -hyp
        hyp_mask = torch.ones((1, 3), dtype=torch.bool)
        ref_mask = hyp_mask.clone()
        weights = torch.tensor([[0.0, 1.0, 0.0]])
        ref_weights = weights.clone()
        if padded:
            ref = torch.cat([ref, torch.ones((1, 1, 2))], dim=1)
            ref_mask = torch.cat([ref_mask, torch.zeros((1, 1), dtype=torch.bool)], dim=1)
            ref_weights = torch.cat([ref_weights, torch.zeros((1, 1))], dim=1)
        if all_layers:
            ref, hyp = ref.unsqueeze(2), hyp.unsqueeze(2)
        return greedy_cos_idf(ref, ref_mask, ref_weights, hyp, hyp_mask, weights, all_layers)

    for original, padded in zip(score(False), score(True)):
        torch.testing.assert_close(original, -torch.ones_like(original))
        torch.testing.assert_close(padded, original)
