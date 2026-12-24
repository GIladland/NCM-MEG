"""Train the semantic-unit stage of the Sherlock BrainMOSAIC adaptation."""

import fcntl
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from admit_glance_sherlock_proof_20261217 import ROOT, read, sha, write
from brainncm.checkpoint_io import atomic_checkpoint
from brainncm.deterministic_execution_20261210 import configure
from brainncm.temporal_memory import ConformerCapture
from prepare_brainmosaic_sherlock11k_20261218 import OUT, PARENT, concepts

PLAN = ROOT/'experiment-plans/brainmosaic_sherlock11k_fit_20261218.json'
MODEL_ROOT = ROOT/'artifacts/frozen_scorers/minilm_1110a243'
BANK = OUT/'minilm_concept_bank.pt'


class SignalRows(Dataset):
    """Exact registered crop and timing, with no semantic labels in model inputs."""

    def __init__(self, folder, positions):
        loader = ROOT.parent / 'BrainDiffusion/ELF/scripts'
        assert sha(loader/'brainmosaic_sherlock_chunks.py') == '55f3bce1e1417f6ac24c9888752f6c1b016fe6a3890cee889b636f0a8ae452cd'
        sys.path.insert(0, str(loader))
        from brainmosaic_sherlock_chunks import LazySignals

        self.reader = LazySignals(folder/'signals.json', max_cache_gb=3)
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        source = int(self.positions[index])
        row = self.reader.rows[source]
        return self.reader[source], index, row['end_sample'] - row['start_sample']


class ConceptModel(nn.Module):
    """Fresh Sherlock Conformer and learned queries over valid MEG frames."""

    def __init__(self, seed, slots):
        super().__init__()
        from brainmagick.brain_model import ConformerBrainModel

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.encoder = ConformerBrainModel(
                in_channels=306, out_channels=1536, n_subjects=1, dropout=.3,
                aggregation='attention', attention_heads=4, use_project_head=True, norm_type='batch',
                conformer_dim=192, conformer_layers=3, conformer_downsample=8,
                conformer_ff_mult=4, conformer_conv_kernel=31,
            )
        self.capture = ConformerCapture(self.encoder)
        self.queries = nn.Parameter(torch.randn(slots, 192) * .02)
        self.attention = nn.MultiheadAttention(192, 4, dropout=.1, batch_first=True)
        self.norm = nn.LayerNorm(192)
        self.semantic = nn.Linear(192, 384)
        self.presence = nn.Linear(192, 1)

    def forward(self, signal, lengths):
        subjects = torch.zeros(len(signal), dtype=torch.long, device=signal.device)
        self.encoder(signal, subjects=subjects, functional=False, segments_length=lengths)
        sequence, _, padding = self.capture.take()
        queries = self.queries.unsqueeze(0).expand(len(signal), -1, -1)
        slots, _ = self.attention(queries, sequence, sequence, key_padding_mask=padding)
        state = self.norm(queries + slots)
        return F.normalize(self.semantic(state), dim=-1), self.presence(state).squeeze(-1)


def set_loss(vectors, presence, target_ids, dictionary):
    """Hungarian set matching, in-batch concept discrimination, and slot occupancy."""
    eligible = sorted({int(i) for row in target_ids for i in row})
    present = torch.zeros_like(presence)
    if not eligible:
        return F.binary_cross_entropy_with_logits(presence, present)
    target_index = {item: i for i, item in enumerate(eligible)}
    scores = vectors @ dictionary[eligible].T
    detached = scores.detach().cpu().numpy()
    assignments = []
    for b, row in enumerate(target_ids):
        if not row:
            continue
        columns = [target_index[item] for item in row]
        slots, matched = linear_sum_assignment(-detached[b][:, columns])
        assignments.extend((b, int(slot), columns[target]) for slot, target in zip(slots, matched))
    batch, slot, target = torch.as_tensor(assignments, device=vectors.device).T
    present[batch, slot] = 1.
    aligned = scores[batch, slot]
    unit_loss = (1 - aligned.gather(1, target[:, None])).mean()
    retrieval_loss = F.cross_entropy(aligned / .07, target)
    return unit_loss + retrieval_loss + F.binary_cross_entropy_with_logits(presence, present)


def embed_units(units, plan, device):
    from transformers import AutoModel, AutoTokenizer

    assert all(sha(MODEL_ROOT/name) == h for name, h in plan['sbert_sha256'].items())
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT, local_files_only=True)
    encoder = AutoModel.from_pretrained(MODEL_ROOT, local_files_only=True).eval().to(device)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(units), 128):
            tokens = tokenizer(units[start:start+128], padding=True, return_tensors='pt').to(device)
            states = encoder(**tokens).last_hidden_state
            mask = tokens.attention_mask[:, :, None]
            parts.append(F.normalize((states * mask).sum(1) / mask.sum(1), dim=-1))
    dictionary = torch.cat(parts).float().clone()
    assert dictionary.shape == (len(units), 384) and torch.isfinite(dictionary).all()
    return dictionary


def predict_units(vectors, presence, dictionary):
    nearest = (vectors @ dictionary.T).argmax(-1).cpu().tolist()
    order = presence.argsort(-1, descending=True).cpu().tolist()
    active = (presence >= 0).cpu().tolist()
    return [list(dict.fromkeys(ids[i] for i in priority if live[i]))
            for ids, priority, live in zip(nearest, order, active)]


def score_units(outputs, truth):
    scores, counts = [], []
    hit_rows = 0
    for prediction, target in zip(outputs, truth, strict=True):
        predicted, reference = set(prediction), set(target)
        hit = len(predicted & reference)
        hit_rows += int(hit > 0)
        scores.append(2 * hit / max(len(predicted) + len(reference), 1))
        counts.append(len(predicted))
    return {'concept_f1': float(np.mean(scores)), 'hit_rows': hit_rows,
            'mean_predicted_units': float(np.mean(counts))}


def prepare_bank(plan, labels):
    """Run the train-only semantic preparation and a real-crop gradient check."""
    source = read(PARENT)
    asset = Path(source['data_root'])
    ready = read(asset/'READY.json')
    assert sha(asset/'READY.json') == source['asset_ready_sha256']
    for file in ('train_indices.npy', 'train/signals.json'):
        assert sha(asset/file) == ready['files'][file], file
    assert ready['files']['train_indices.npy'] == labels['selected_indices_sha256']
    split = SignalRows(asset/'train', np.load(asset/'train_indices.npy', allow_pickle=False))
    indices = [i for i, ids in enumerate(labels['training_row_unit_ids']) if ids][:4]
    rows = [split[i] for i in indices]
    signal = torch.as_tensor(np.stack([row[0] for row in rows]), dtype=torch.float32)
    lengths = [row[2] for row in rows]
    dictionary = embed_units(labels['ordered_units'], plan, torch.device('cpu'))
    torch.manual_seed(plan['seed'])
    model = ConceptModel(plan['seed'], plan['slots'])
    logits, presence = model(signal, lengths)
    assert logits.shape == (4, plan['slots'], 384)
    loss = set_loss(logits, presence, [labels['training_row_unit_ids'][i] for i in indices], dictionary)
    assert torch.isfinite(loss)
    loss.backward()
    for parameters in (model.encoder.parameters(), model.semantic.parameters(), model.presence.parameters()):
        assert any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in parameters)
    atomic_checkpoint({'vectors': dictionary, 'inventory_sha256': plan['inventory_sha256']}, BANK)
    write(OUT/'fit_preflight.json', {'status': 'PASSED_CONCEPT_GRADIENT_PROOF',
                                     'job_id': os.environ['SLURM_JOB_ID'], 'bank_sha256': sha(BANK),
                                     'plan_sha256': sys.argv[1], 'concept_units': len(dictionary),
                                     'real_training_rows_probed': len(rows), 'optimizer_updates': 0})


@torch.no_grad()
def evaluate(model, dev, dictionary, controls, frequency, device):
    model.eval()
    outputs = []
    for signal, _, lengths in DataLoader(dev, batch_size=16):
        vectors, presence = model(signal.to(device, dtype=torch.float32), lengths.tolist())
        outputs.extend(predict_units(vectors, presence, dictionary))
    return {'matched': outputs, 'duration': [outputs[i] for i in controls['duration_matched']],
            'shuffled': [outputs[i] for i in controls['shuffled']],
            'training_frequency': [frequency[:len(row)] for row in outputs],
            'absent': [[] for _ in outputs]}


def main():
    assert ROOT.cwd() == ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    assert sha(PLAN) == sys.argv[1]
    plan = read(PLAN)
    assert sha(Path(__file__)) == plan['worker_sha256'] and sha(PARENT) == plan['baseline_manifest_sha256']
    torch.set_num_threads(4)
    seed, epochs = plan['seed'], plan['epochs']
    prep = read(OUT/'preparation.json')
    labels_path = OUT/'training_units.unembedded.json'
    assert sha(labels_path) == prep['inventory_sha256'] == plan['inventory_sha256']
    labels = read(labels_path)
    units = labels['ordered_units']
    if len(sys.argv) == 3 and sys.argv[2] == 'prepare':
        prepare_bank(plan, labels)
        return
    assert 'L40S' in torch.cuda.get_device_name()
    runtime = configure()
    proof = read(OUT/'fit_preflight.json')
    assert proof['status'] == 'PASSED_CONCEPT_GRADIENT_PROOF' and proof['plan_sha256'] == sys.argv[1]
    assert sha(BANK) == proof['bank_sha256']
    source = read(PARENT)
    assert (source['training_rows'], source['validation_rows']) == (11092, 278)
    assert source['confirmation_path'] is None and not source['final_test_opened']
    asset = Path(source['data_root'])
    assert sha(asset/'READY.json') == source['asset_ready_sha256']
    ready = read(asset/'READY.json')
    for file in ('train_indices.npy','train/signals.json','train/metadata.npz',
                 'validation/signals.json','validation/metadata.npz'):
        assert sha(asset/file) == ready['files'][file], file
    assert ready['files']['train_indices.npy'] == labels['selected_indices_sha256']
    controls_path = Path(source['validation_controls_path'])
    assert sha(controls_path) == source['parents']['canonical_acquisition_control_maps']['sha256']
    controls = read(controls_path)
    train, dev = SignalRows(asset/'train', np.load(asset/'train_indices.npy', allow_pickle=False)), SignalRows(
        asset/'validation', np.arange(278),
    )
    assert len(train) == len(labels['training_row_unit_ids']) == 11092
    train_groups = {train.reader.rows[int(i)]['group'] for i in train.positions}
    dev_groups = [row['group'] for row in dev.reader.rows]
    assert not train_groups.intersection(dev_groups)
    for name in ('duration_matched', 'shuffled'):
        assert sorted(controls[name]) == list(range(278))
        assert all(i != j and dev_groups[i] == dev_groups[j] for i,j in enumerate(controls[name]))
    target_ids = labels['training_row_unit_ids']
    frequency = sorted(range(len(units)), key=lambda i: (-labels['unit_document_counts'][i], i))
    device = torch.device('cuda')
    bank = torch.load(BANK, map_location='cpu', weights_only=True)
    assert bank['inventory_sha256'] == plan['inventory_sha256']
    dictionary = bank['vectors'].to(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = ConceptModel(seed, plan['slots']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    dest = OUT/'fit'
    dest.mkdir(mode=0o700)
    atomic_checkpoint({'units': units, 'vectors': dictionary.cpu(), 'inventory_sha256': plan['inventory_sha256']},
                      dest/'concept_bank.pt')
    write(dest/'start.json', {'job_id': os.environ['SLURM_JOB_ID'], 'plan_sha256': sys.argv[1],
                             'training_rows': len(train), 'validation_rows': len(dev), 'runtime': runtime})
    total_updates = 0
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch))
        loss_sum = 0.
        for signal, positions, lengths in DataLoader(train, batch_size=16, sampler=order.tolist()):
            optimizer.zero_grad(set_to_none=True)
            vectors, presence = model(signal.to(device, dtype=torch.float32), lengths.tolist())
            loss = set_loss(vectors, presence, [target_ids[i] for i in positions.tolist()], dictionary)
            loss.backward()
            if total_updates == 0:
                for parameters in (model.encoder.parameters(), model.semantic.parameters(), model.presence.parameters()):
                    assert any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in parameters)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total_updates += 1
            loss_sum += loss.detach().item() * len(positions)
            if total_updates == 1 or total_updates % 100 == 0:
                print(f'optimizer_update={total_updates} epoch={epoch} loss={loss.item():.6f}', flush=True)
        outputs = evaluate(model, dev, dictionary, controls, frequency, device)
        with np.load(asset/'validation/metadata.npz', allow_pickle=False) as archive:
            assert archive['group'].tolist() == dev_groups
            truth = [concepts(text) for text in archive['sentence'].tolist()]
        panel = {condition: score_units([[units[i] for i in ids] for ids in rows], truth)
                 for condition, rows in outputs.items()}
        capture = {'epoch': epoch, 'updates': total_updates, 'plan_sha256': sys.argv[1],
                   'training_loss': loss_sum/len(train), 'development_rows': len(truth), 'concept_metrics': panel}
        # Persist the model and render-ready unit IDs. Sentence generation is a separate evaluation.
        with (ROOT/'campaign-status/no_ada_20261111/dispatcher.lock').open('r+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            core = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
            size = sum(t.numel() * t.element_size() for t in core.values())
            import shutil
            assert shutil.disk_usage(dest).free > plan['minimum_free_bytes'] + size + 8*2**20
            checkpoint = dest/f'epoch_{epoch:03d}.pt'
            atomic_checkpoint({'models': core, **capture}, checkpoint)
        write(dest/f'epoch_{epoch:03d}.units.json', outputs)
        write(dest/f'epoch_{epoch:03d}.json', {**capture, 'checkpoint_sha256': sha(checkpoint)})
        print(json.dumps(capture), flush=True)
    assert total_updates == epochs * math.ceil(len(train)/16)
    write(dest/'complete.json', {'status': 'COMPLETED_CONCEPT_PILOT', 'epochs': epochs,
                                 'updates': total_updates, 'sentence_renderer_run': False})


if __name__ == '__main__':
    main()
