import torch
from torch import nn
from brainncm.masked_temporal_batchnorm import MaskedTemporalBatchNorm, replace_temporal_bn


def test_all_valid_matches_original_outputs_gradients_and_buffers():
    torch.manual_seed(82)
    original = nn.BatchNorm1d(3).double()
    masked = MaskedTemporalBatchNorm(3).double()
    masked.load_state_dict(original.state_dict())
    x = torch.randn(4, 3, 9, dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    masked.valid_time = torch.ones(4, 9, dtype=torch.bool)
    a, b = original(x), masked(y)
    assert torch.equal(a, b)
    weight = torch.randn_like(a)
    (a * weight).sum().backward(); (b * weight).sum().backward()
    assert torch.equal(x.grad, y.grad)
    assert all(torch.equal(v, masked.state_dict()[k]) for k, v in original.state_dict().items())


def test_padding_excluded_and_running_variance_is_unbiased():
    a = MaskedTemporalBatchNorm(1, momentum=1).double()
    b = MaskedTemporalBatchNorm(1, momentum=1).double()
    x = torch.tensor([[[1., 3., 1000., -1000.]]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([[[1., 3., -7., 9., 2., 5.]]], dtype=torch.double)
    a.valid_time = torch.tensor([[True, True, False, False]])
    b.valid_time = torch.tensor([[True, True, False, False, False, False]])
    p, q = a(x), b(y)
    assert torch.equal(p[:, :, :2], q[:, :, :2])
    assert torch.equal(a.running_mean, torch.tensor([2.], dtype=torch.double))
    assert torch.equal(a.running_var, torch.tensor([2.], dtype=torch.double))
    assert torch.equal(a.running_mean, b.running_mean) and torch.equal(a.running_var, b.running_var)
    p[:, :, 0].sum().backward()
    assert torch.equal(x.grad[:, :, 2:], torch.zeros_like(x.grad[:, :, 2:]))


def test_cumulative_average_eval_and_checkpoint_reload():
    a = MaskedTemporalBatchNorm(2, momentum=None).double()
    a.valid_time = torch.tensor([[True, True, False]])
    a(torch.tensor([[[1., 3., 50.], [2., 6., 99.]]], dtype=torch.double))
    a(torch.tensor([[[3., 5., -50.], [4., 8., -99.]]], dtype=torch.double))
    assert torch.equal(a.running_mean, torch.tensor([3., 5.], dtype=torch.double))
    b = MaskedTemporalBatchNorm(2, momentum=None).double(); b.load_state_dict(a.state_dict())
    b.valid_time = a.valid_time
    a.eval(); b.eval()
    x = torch.randn(1, 2, 3, dtype=torch.double)
    assert torch.equal(a(x), b(x))


def test_replacement_preserves_rng_parameters_and_excludes_projection_head():
    model = nn.Module()
    model.frontend = nn.Sequential(nn.Conv1d(2, 2, 1), nn.BatchNorm1d(2))
    model.layers = nn.ModuleList([nn.Sequential(nn.BatchNorm1d(2))])
    model.projection_head = nn.Sequential(nn.BatchNorm1d(2))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    assert replace_temporal_bn(model) == ['frontend.1', 'layers.0.0']
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert not isinstance(model.projection_head[0], MaskedTemporalBatchNorm)
