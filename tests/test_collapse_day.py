import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from brainncm.collapse_day_objective import LEVELS, code_loss, coarse_margin, training_step


def test_equal_level_weight_changes_each_levels_gradient_share():
    logits = torch.zeros(2, 200, 3, requires_grad=True)
    labels = torch.zeros(2, 200, dtype=torch.long)
    loss, levels = code_loss(logits, labels, reduction='per_level')
    loss.backward()
    shares = torch.stack([g.abs().sum() for g in logits.grad.split(LEVELS, dim=1)])
    assert torch.allclose(shares, shares[0].expand_as(shares))
    assert torch.allclose(loss, levels.mean())
    old, _ = code_loss(logits.detach(), labels, reduction='per_position')
    assert torch.equal(old, F.cross_entropy(logits.detach().flatten(0, 1), labels.flatten()))
    with pytest.raises(ValueError):
        code_loss(logits[:, 4:], labels[:, 4:], reduction='per_level')


def test_coarse_margin_uses_only_coarse_labels_excludes_dropped_and_restores_modes():
    net = nn.Sequential(nn.Linear(2, 3), nn.Dropout(.8))
    net.train(); net[1].eval()
    prefix = torch.tensor([[[1., 0.]], [[0., 1.]], [[2., 2.]]], requires_grad=True)
    mask = torch.zeros(3, 1, dtype=torch.bool)
    labels = torch.zeros(3, 200, dtype=torch.long)
    inputs = torch.zeros(3, 200, 2)
    forward = lambda n, i, p, m: n(p.mean(1)).unsqueeze(1).expand(-1, 200, -1)
    drop = torch.tensor([False, False, True])
    a = coarse_margin(net, inputs, prefix, mask, labels, drop, forward, .2)
    changed = labels.clone(); changed[:, 4:] = 2
    b = coarse_margin(net, inputs, prefix, mask, changed, drop, forward, .2)
    assert torch.equal(a, b) and net.training and not net[1].training
    a.backward()
    assert prefix.grad[2].abs().sum() == 0
    zero = coarse_margin(net, inputs, prefix, mask, labels, torch.tensor([True, False, True]), forward, .2)
    assert zero == 0


@pytest.mark.parametrize('reduction,weight', [('per_level', 0.), ('per_position', .1), ('per_level', .1)])
def test_all_32_training_rows_and_both_word_heads_receive_gradients(reduction, weight):
    from brainncm.joint_lexical_objective import PairedWordHead
    class Conformer(nn.Module):
        def __init__(self):
            super().__init__(); self.linear = nn.Linear(6, 8); self.seen = []
        def forward(self, x, **kw):
            self.seen.extend(x[:, 0].tolist()); return self.linear(x)
    class Bridge(nn.Module):
        def __init__(self):
            super().__init__(); self.linear = nn.Linear(8, 384)
        def forward(self, x, dropout_mask):
            p = self.linear(x).unsqueeze(1).expand(-1, 16, -1)
            return p, torch.zeros(len(x), 16, dtype=torch.bool)
    class Net(nn.Linear):
        levels = LEVELS
    c, b, n, head = Conformer(), Bridge(), Net(384, 4), PairedWordHead(3, 4)
    signals = torch.randn(32, 6); signals[:, 0] = torch.arange(32)
    targets = torch.zeros(32, 7); targets[:, 0] = 1; targets[:, 3] = 1
    values = training_step(conformer=c, bridge=b, net=n, head=head, signals=signals,
        target_ada=torch.randn(32, 8), positions=torch.arange(32), lengths=[1]*32,
        train_codes=torch.randint(0, 4, (32, 200)), targets=targets,
        domain_ids=torch.zeros(32, dtype=torch.long), condition=lambda p, ids: p,
        tk=SimpleNamespace(vqvae=None),
        optimizer_spec={'condition_dropout': 0., 'semantic_cosine_weight': 3.,
            'semantic_contrastive_weight': 2., 'contrastive_temperature': .07},
        objective={'all_word_weight': .1, 'code_reduction': reduction,
            'margin_weight': weight, 'margin_nll_gap': .2},
        inputs_from_codes=lambda v, codes, net: (torch.zeros(len(codes), 200, 1), codes),
        forward=lambda net, inp, prefix, mask: net(prefix.mean(1)).unsqueeze(1).expand(-1, 200, -1),
        contrastive=lambda p, t, temp: (p-t).square().mean(), device=torch.device('cpu'))
    assert c.seen == list(range(32)) and all(torch.isfinite(x) for x in values)
    for module in [c, b, n, head.strict_head, head.all_head]:
        assert sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None) > 0
    assert all(f'train/code_level_{j}' in head.last_losses for j in range(9))


def test_runtime_retains_full_resume_and_removes_fitted_initialization_and_duplicate_export():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_collapse_day import build_source
    source = build_source()
    assert 'from validate_collapse_day import validate' in source
    assert 'saved_parent' not in source and 'ncm034_epoch20' not in source
    assert 'a.output_dir/"last.pt"' not in source
    for key in ['optimizer.state_dict()', 'python_rng', 'numpy_rng', 'torch_rng', 'cuda_rng', 'held_history']:
        assert key in source


def test_day_plan_has_all_fixed_endpoints_and_identical_frozen_decoder():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from submit_collapse_day import plans
    from evaluate_collapse_day import build_source
    initial, remaining = plans()
    assert initial[:3] == [(n, 2, '00:45:00') for n in [209, 213, 217]]
    assert initial[3:] == [(n, 5000, '08:00:00') for n in [210, 214, 218]]
    assert remaining[:3] == [(n, 10000, '12:00:00') for n in [211, 215, 219]]
    for n in [212, 216, 220]:
        assert [end for eid, end, wall in remaining if eid == n] == list(range(5000, 60001, 5000))
    source = build_source()
    assert "ids=[{'212':221,'216':222,'220':223}[a.pair]]" in source
    assert "choices=['212','216','220']" in source
    assert "['control'] if len(ids)==1" in source
    assert source.index("save(output/'TRAIN_ONLY_REPLAY_PASSED.json'") < source.index('held=MEGOnlyRows')


def test_joint_comparison_rejects_unequal_updates_and_reports_both_f1s():
    from watch_collapse_day import compare_native
    from brainncm.collapse_diagnostics import collapse_diagnostics
    from brainncm.wandb_validation_contract import CONTROLS
    p = {'targets': ['The door opened'] * 400, 'groups': ['recording'] * 400, 'update': 1415,
         'outputs': {c: ['The door opened' if c == 'matched' else 'The chair'] * 400 for c in CONTROLS}}
    p['collapse_diagnostics'] = collapse_diagnostics(p['outputs'])
    result = compare_native(p, p)
    assert result['both_f1s_at_least_baseline']
    assert result['matched_f1_deltas'] == {'f1_content': 0., 'f1_words': 0.}
    with pytest.raises(ValueError):
        compare_native(p, {**p, 'update': 2830})
