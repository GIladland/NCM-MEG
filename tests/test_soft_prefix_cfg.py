import pytest
import torch

from brainncm.soft_prefix_cfg import classifier_free_logits


def test_zero_scale_and_coarsest_level_are_exactly_conditional():
    conditional = torch.tensor([[[1.0, 2.0]]])
    unconditional = torch.tensor([[[4.0, -3.0]]])
    assert torch.equal(
        classifier_free_logits(
            conditional, unconditional, guidance_scale=0.0,
            level_index=8, number_of_levels=9,
        ),
        conditional,
    )
    assert torch.equal(
        classifier_free_logits(
            conditional, unconditional, guidance_scale=2.0,
            level_index=0, number_of_levels=9,
        ),
        conditional,
    )


def test_final_level_uses_requested_guidance_strength():
    conditional = torch.tensor([1.0, 3.0])
    unconditional = torch.tensor([0.5, 5.0])
    actual = classifier_free_logits(
        conditional, unconditional, guidance_scale=1.5,
        level_index=8, number_of_levels=9,
    )
    assert torch.allclose(actual, conditional + 1.5 * (conditional - unconditional))


def test_intermediate_level_is_linearly_annealed_and_validated():
    conditional = torch.tensor([2.0])
    unconditional = torch.tensor([1.0])
    actual = classifier_free_logits(
        conditional, unconditional, guidance_scale=2.0,
        level_index=2, number_of_levels=5,
    )
    assert torch.allclose(actual, torch.tensor([3.0]))
    with pytest.raises(ValueError):
        classifier_free_logits(
            conditional, unconditional, guidance_scale=-1.0,
            level_index=0, number_of_levels=5,
        )
    with pytest.raises(ValueError):
        classifier_free_logits(
            conditional, torch.ones(2), guidance_scale=1.0,
            level_index=0, number_of_levels=5,
        )
