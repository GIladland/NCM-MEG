import ast
import unittest

import torch
from torch import nn
from brainncm.dual_encoder_runtime import DualEncoder, assert_independent
from brainncm.dual_encoder_source import transformed_main


class Subject(nn.Module):
    def forward(self, x, subjects):
        return x


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(192, 192)

    def forward(self, x, key_padding_mask):
        return self.projection(x)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(4, 192)
        self.subject_layer = Subject()
        self.frontend = nn.Sequential(nn.Conv1d(192, 192, 1, stride=2), nn.BatchNorm1d(192))
        self.layers = nn.ModuleList([Layer()])
        self.pool_attn = nn.Linear(192, 192)
        self.output_norm = nn.LayerNorm(192)
        self.output = nn.Linear(192, 1536)
        self.projection_head = nn.Identity()
        self.query = nn.Parameter(torch.randn(1, 192))

    def _downsample_mask(self, lengths, *, input_len, output_len, stride, device):
        return torch.arange(output_len, device=device)[None] >= torch.tensor(
            [(n+stride-1)//stride for n in lengths], device=device)[:, None]

    def forward(self, signals, *, subjects, functional, segments_length):
        x = self.project(signals.transpose(1, 2)).transpose(1, 2)
        x = self.frontend(x).transpose(1, 2)
        mask = self._downsample_mask(segments_length, input_len=signals.shape[-1],
                                    output_len=x.shape[1], stride=2, device=x.device)
        for layer in self.layers:
            x = layer(x, key_padding_mask=mask)
        return self.output(self.output_norm(x.mean(1)))


class DualEncoderTests(unittest.TestCase):
    def test_semantic_loss_does_not_update_temporal_parameters_or_buffers(self):
        torch.manual_seed(82)
        model = DualEncoder(Encoder()).eval()
        original = {k: v.clone() for k, v in model.temporal.state_dict().items()}
        inputs = torch.randn(2, 4, 20)
        output = model(inputs, subjects=torch.zeros(2, dtype=torch.long), segments_length=[20, 16])
        self.assertEqual(output.shape, (2, 3072))
        loss = (output[:, :1536] * torch.randn(2, 1536)).sum()
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.semantic.parameters()))
        self.assertTrue(all(p.grad is None or p.grad.count_nonzero() == 0 for p in model.temporal.parameters()))
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.grad is not None and p.grad.count_nonzero() > 0], lr=.01)
        optimizer.step()
        for k, v in model.temporal.state_dict().items():
            torch.testing.assert_close(v, original[k], rtol=0, atol=0)
        assert_independent(model.semantic, model.temporal)

    def test_generation_features_train_both_encoders_and_reload_exactly(self):
        model = DualEncoder(Encoder()).eval()
        inputs = torch.randn(2, 4, 20)
        kwargs = dict(subjects=torch.zeros(2, dtype=torch.long), segments_length=[20, 16])
        output = model(inputs, **kwargs)
        (output * torch.randn_like(output)).sum().backward()
        for branch in [model.semantic, model.temporal]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters() if p.requires_grad))
        copy = DualEncoder(Encoder()).eval()
        copy.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(copy(inputs, **kwargs), output.detach(), rtol=0, atol=0)
        model.temporal.project.weight = model.semantic.project.weight
        with self.assertRaises(ValueError):
            assert_independent(model.semantic, model.temporal)

    def test_training_keeps_encoder_lr_and_installs_forward_telemetry(self):
        source = transformed_main()
        compile(source, '<dual>', 'exec')
        self.assertIn("group.startswith('conformer')", source)
        self.assertIn('audit_training_routes(models,train,labels,out,identity)', source)
        self.assertIn('epoch_loss_dynamics_row(', source)
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
        self.assertFalse(any(isinstance(n.func, ast.Attribute) and n.func.attr == 'cosine_similarity' for n in calls))


if __name__ == '__main__':
    unittest.main()
