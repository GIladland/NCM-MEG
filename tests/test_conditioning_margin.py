import pytest
import torch

from brainncm.conditioning_margin import likelihood_margin_loss, roll_active_prefix, soft_prefix_margin


def test_derangement_excludes_dropped_rows_and_preserves_target_order():
    prefix = torch.arange(4.).reshape(4, 1, 1).requires_grad_()
    mask = torch.zeros(4, 1, dtype=torch.bool)
    active, negative, _ = roll_active_prefix(
        prefix, mask, torch.tensor([False, True, False, False])
    )
    assert active.tolist() == [0, 2, 3]
    assert negative.flatten().tolist() == [3, 0, 2]
    negative.sum().backward()
    assert prefix.grad.flatten().tolist() == [1, 0, 1, 1]


def test_margin_sign_rewards_correct_condition_and_reaches_both_branches():
    labels = torch.tensor([[0]])
    good = torch.tensor([[[4., 0.]]], requires_grad=True)
    bad = torch.tensor([[[0., 4.]]], requires_grad=True)
    assert likelihood_margin_loss(good, bad, labels).item() == 0
    loss = likelihood_margin_loss(bad, good, labels)
    loss.backward()
    assert loss.item() > .2
    assert good.grad.abs().sum() > 0
    assert bad.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        likelihood_margin_loss(good, bad, torch.ones(2, 1, dtype=torch.long))


def test_insufficient_active_rows_produces_no_negative_pair():
    prefix = torch.ones(2, 3, 4)
    active, negative, _ = roll_active_prefix(
        prefix, torch.zeros(2, 3, dtype=torch.bool), torch.tensor([True, False])
    )
    assert len(active) == len(negative) == 0


def test_margin_preserves_nested_modes_rng_and_gradient_path():
    net = torch.nn.Sequential(torch.nn.Dropout(.8), torch.nn.Linear(2, 2))
    net.train()
    net[1].eval()
    prefix = torch.randn(2, 1, 2, requires_grad=True)
    state = torch.get_rng_state().clone()
    observed = []

    def forward(model, inputs, conditioning, mask):
        observed.append((model.training, torch.is_grad_enabled()))
        return model(conditioning)

    loss = soft_prefix_margin(net, torch.ones(2, 1, 2), prefix,
                             torch.zeros(2, 1, dtype=torch.bool),
                             torch.tensor([[0], [1]]), torch.zeros(2, dtype=torch.bool), forward)
    loss.backward()
    assert observed == [(False, True), (False, True)]
    assert net.training and not net[1].training
    assert torch.equal(state, torch.get_rng_state())
    assert prefix.grad is not None
