#!/usr/bin/env python3
"""Synthetic CPU numerical validation; no development/test data access."""
import argparse
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def main():
    import torch
    from torch import nn
    from brainncm.ordered_prefix import ordered_bins, PackedMEG, HybridPrefix, training_step
    from brainncm.soft_prefix import ADASoftPrefix
    from brainncm.joint_lexical_objective import PairedWordHead
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    x = torch.randn(2, 16, 192, requires_grad=True)
    mask = torch.arange(16)[None] >= torch.tensor([8, 13])[:, None]
    bins = ordered_bins(x, mask)
    changed = x.detach().clone(); changed[mask] = 10000
    assert torch.equal(bins, ordered_bins(changed, mask))
    reversed_x = x.detach().clone()
    for i, length in enumerate([8, 13]):
        reversed_x[i, :length] = reversed_x[i, :length].flip(0)
    assert not torch.allclose(bins, ordered_bins(reversed_x, mask))
    bins.sum().backward()
    assert x.grad[mask].abs().sum() == 0
    assert ordered_bins(torch.randn(1, 1, 192), torch.zeros(1, 1, dtype=torch.bool)).shape == (1, 8, 192)
    try:
        ordered_bins(x, torch.ones_like(mask))
    except ValueError:
        pass
    else:
        raise AssertionError('Empty window accepted')

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(6, 192)
            self.pool_attn = nn.MultiheadAttention(192, 4, batch_first=True)
            self.output = nn.Linear(192, 1536)
            self.seen = []
        def forward(self, signal, **kw):
            self.seen.extend(signal[:, 0, 0].tolist())
            s = self.projection(signal)
            mask = torch.arange(s.shape[1])[None] >= torch.tensor(kw['segments_length'])[:, None]
            pooled = self.pool_attn(s[:, :1], s, s, key_padding_mask=mask, need_weights=False)[0]
            return self.output(pooled[:, 0])

    results = []
    for mode, width in [('pooled', 768), ('ordered', 768), ('ordered', 3072)]:
        torch.manual_seed(82)
        model = PackedMEG(Encoder(), mode)
        semantic = ADASoftPrefix()
        before = torch.get_rng_state().clone()
        bridge = HybridPrefix(semantic, width)
        assert torch.equal(before, torch.get_rng_state())
        replay_signals = torch.randn(2, 16, 6)
        packed = model(replay_signals, segments_length=[8, 13])
        prefix, padding = bridge(packed)
        assert prefix.shape == (2, 512, 384) and (~padding).sum(1).tolist() == [24, 24]
        assert prefix[:, 24:].abs().sum() == 0
        sem, _ = semantic(packed[:, :1536])
        assert torch.equal(prefix[:, :16], sem[:, :16])
        null, _ = bridge(packed, force_null=True)
        othernull, _ = bridge(torch.randn_like(packed) * 10, force_null=True)
        assert torch.equal(null, othernull)
        dropped, _ = bridge(packed, dropout_mask=torch.tensor([True, False]))
        assert torch.equal(dropped[0], null[0]) and torch.equal(dropped[1], prefix[1])
        order = torch.tensor([1, 0])
        shuffled, _ = bridge(packed[order])
        assert torch.allclose(shuffled, prefix[order], atol=1e-6)
        blob = io.BytesIO()
        torch.save({'encoder': model.state_dict(), 'bridge': bridge.state_dict()}, blob)
        blob.seek(0)
        state = torch.load(blob, weights_only=True)
        replay_model = PackedMEG(Encoder(), mode)
        replay_bridge = HybridPrefix(ADASoftPrefix(), width)
        replay_model.load_state_dict(state['encoder'], strict=True)
        replay_bridge.load_state_dict(state['bridge'], strict=True)
        replay_packed = replay_model(replay_signals, segments_length=[8, 13])
        assert torch.equal(packed, replay_packed)
        assert torch.equal(prefix, replay_bridge(replay_packed)[0])
        altered_side = packed.detach().clone()
        altered_side[:, 1536:] = altered_side[:, 1536:].flip(1)
        altered_prefix = bridge(altered_side)[0]
        assert torch.equal(prefix[:, :16], altered_prefix[:, :16])
        assert not torch.equal(prefix[:, 16:24], altered_prefix[:, 16:24])

        net = nn.Linear(384, 4)
        head = PairedWordHead(3)
        signals = torch.randn(32, 16, 6); signals[:, 0, 0] = torch.arange(32)
        model.encoder.seen.clear()
        values = training_step(conformer=model, bridge=bridge, net=net, head=head, signals=signals,
            target_ada=torch.randn(32, 1536), positions=torch.arange(32), lengths=[16] * 32,
            train_codes=torch.randint(0, 4, (32, 4)), targets=torch.tensor([[1., 0., 0.]] * 32),
            domain_ids=torch.zeros(32, dtype=torch.long), condition=lambda p, ids: p,
            tk=SimpleNamespace(vqvae=None),
            optimizer_spec={'condition_dropout': 0., 'semantic_cosine_weight': 3.,
                'semantic_contrastive_weight': 2., 'contrastive_temperature': .07},
            objective={'all_word_weight': 0., 'margin_weight': 0.},
            inputs_from_codes=lambda v, codes, net: (torch.zeros(len(codes), 4, 1), codes),
            forward=lambda n, inp, pref, mask: n(pref[:, :24].mean(1)).unsqueeze(1).expand(-1, 4, -1),
            contrastive=lambda pred, target, temp: (pred-target).square().mean(), device=torch.device('cpu'))
        assert model.encoder.seen == list(range(32))
        assert all(torch.isfinite(v) for v in values)
        for module in [model, bridge.semantic, bridge.side, net, head]:
            assert sum(float(q.grad.abs().sum()) for q in module.parameters() if q.grad is not None) > 0
        results.append({'mode': mode, 'width': width, 'encoder_parameters': sum(q.numel() for q in model.parameters()),
                        'bridge_parameters': sum(q.numel() for q in bridge.parameters())})
    from run_ordered_prefix import build_source
    source = build_source()
    assert 'saved_parent' not in source and 'ncm034_epoch20' not in source
    report = {'status': 'PASSED', 'arms': results, 'synthetic_only': True,
        'masked_padding_invariance': True, 'order_sensitivity': True, 'short_window_and_empty_checks': True,
        'whole_condition_null_dropout_and_shuffle': True, 'semantic16_prefix_unchanged': True,
        'training_rng_unchanged_by_new_bridge': True, 'complete_model_state_replay': True,
        'all32_training_rows_and_all_parameter_groups_gradients': True,
        'scientific_optimizer_updates': 0, 'real_data_generations': 0, 'final_test_opened': False}
    from validate_clean_direct import sha
    from register_ordered_prefix import FILES, CONTRACT
    base = json.loads((ROOT / 'experiment-manifests/NCM-192.json').read_text())
    report['source_sha256'] = {rel: sha(ROOT / rel) for rel in set(FILES + list(base['sources'])) if rel != CONTRACT}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
