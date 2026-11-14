#!/usr/bin/env python3
"""Numerical synthetic-input checks in ARC's training PyTorch environment."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def main():
    import torch
    from torch import nn
    from brainncm.collapse_day_objective import LEVELS, code_loss, coarse_margin, training_step
    from brainncm.joint_lexical_objective import PairedWordHead
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    logits = torch.zeros(2, 200, 3, requires_grad=True); labels = torch.zeros(2, 200, dtype=torch.long)
    loss, levels = code_loss(logits, labels, reduction='per_level'); loss.backward()
    shares = torch.stack([g.abs().sum() for g in logits.grad.split(LEVELS, dim=1)])
    assert torch.allclose(shares, shares[0].expand_as(shares))
    old, _ = code_loss(logits.detach(), labels, reduction='per_position')
    assert torch.equal(old, torch.nn.functional.cross_entropy(logits.detach().flatten(0, 1), labels.flatten()))
    net = nn.Linear(2, 3); prefix = torch.randn(3, 1, 2, requires_grad=True)
    mask = torch.zeros(3, 1, dtype=torch.bool); targets = torch.zeros(3, 200, dtype=torch.long)
    inputs = torch.zeros(3, 200, 2); drop = torch.tensor([False, False, True])
    forward = lambda n, i, p, m: n(p.mean(1)).unsqueeze(1).expand(-1, 200, -1)
    first = coarse_margin(net, inputs, prefix, mask, targets, drop, forward, .2)
    targets[:, 4:] = 2
    assert torch.equal(first, coarse_margin(net, inputs, prefix, mask, targets, drop, forward, .2))
    first.backward(); assert prefix.grad[2].abs().sum() == 0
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
    for reduction, weight in [('per_level', 0.), ('per_position', .1), ('per_level', .1)]:
        c, b, n, head = Conformer(), Bridge(), Net(384, 4), PairedWordHead(3, 4)
        signals = torch.randn(32, 6); signals[:, 0] = torch.arange(32)
        labels = torch.zeros(32, 7); labels[:, 0] = 1; labels[:, 3] = 1
        values = training_step(conformer=c, bridge=b, net=n, head=head, signals=signals,
            target_ada=torch.randn(32, 8), positions=torch.arange(32), lengths=[1]*32,
            train_codes=torch.randint(0, 4, (32, 200)), targets=labels,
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
    from run_collapse_day import build_source
    from evaluate_collapse_day import build_source as coarse_source
    build_source(); coarse_source()
    result = {'status': 'PASSED', 'torch_version': torch.__version__, 'synthetic_inputs_only': True,
        'equal_per_level_gradient_share': True, 'baseline_reduction_identical': True,
        'coarse_margin_ignores_later_labels': True, 'dropped_prefix_excluded': True,
        'all32_rows_all3_arms_and_both_word_heads_gradients': True, 'generated_runtimes_compile': True,
        'scientific_optimizer_updates': 0, 'real_data_generations': 0, 'final_test_opened': False}
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
