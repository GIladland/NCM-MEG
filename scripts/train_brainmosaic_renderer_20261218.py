"""Fit a local concept-to-sentence renderer on the Sherlock training split."""

import argparse
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from admit_glance_sherlock_proof_20261217 import ROOT, read, sha, write
from brainncm.checkpoint_io import atomic_checkpoint
from prepare_brainmosaic_sherlock11k_20261218 import OUT, PARENT, concepts, reconstruction_prompt

PLAN = ROOT/'experiment-plans/brainmosaic_sherlock11k_renderer_20261218.json'
PUBLIC_MODEL = ROOT/'artifacts/t5_small_df1b051c_sequence_teacher'


class LowRankProjection(nn.Module):
    """Train a small residual adapter while keeping the released projection fixed."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


def load_renderer(plan, device):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    for name, digest in plan['base_model_sha256'].items():
        assert sha(PUBLIC_MODEL/name) == digest, name
    tokenizer = AutoTokenizer.from_pretrained(PUBLIC_MODEL, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(PUBLIC_MODEL, local_files_only=True).requires_grad_(False)
    for layer in model.modules():
        if type(layer).__name__ == 'T5Attention':
            layer.q = LowRankProjection(layer.q, plan['rank'])
            layer.v = LowRankProjection(layer.v, plan['rank'])
    assert len(adapter_parameters(model)) == 72
    return tokenizer, model.to(device)


def adapter_parameters(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def tokenized_examples(tokenizer, inputs, references):
    prompts = tokenizer(inputs, truncation=False)['input_ids']
    labels = tokenizer(text_target=references, truncation=False)['input_ids']
    assert max(map(len, prompts)) <= 128 and max(map(len, labels)) <= 128
    return list(zip(prompts, labels))


def train(plan, digest):
    source = read(PARENT)
    assert sha(PARENT) == plan['baseline_manifest_sha256'] and source['training_rows'] == 11092
    path = OUT/'training_units.unembedded.json'
    assert sha(path) == plan['inventory_sha256']
    inventory = read(path)
    asset = Path(source['data_root'])
    assert sha(asset/'READY.json') == source['asset_ready_sha256']
    ready = read(asset/'READY.json')
    indices_path, metadata_path = asset/'train_indices.npy', asset/'train/metadata.npz'
    assert sha(indices_path) == ready['files']['train_indices.npy'] == inventory['selected_indices_sha256']
    assert sha(metadata_path) == ready['files']['train/metadata.npz']
    indices = np.load(indices_path, allow_pickle=False)
    with np.load(metadata_path, allow_pickle=False) as data:
        references = data['sentence'][indices].tolist()
        assert set(data['domain'][indices].tolist()) == {'sherlock'}
    units = inventory['ordered_units']
    ids = inventory['training_row_unit_ids']
    assert len(references) == len(ids) == 11092
    recovered = [[units[i] for i in row] for row in ids]
    assert all(concepts(text) == row for text,row in zip(references,recovered))
    prompts = [reconstruction_prompt(row[:plan['concept_slot_cap']]) for row in recovered]
    device = torch.device('cpu')
    torch.set_num_threads(4)
    torch.manual_seed(plan['seed'])
    tokenizer, model = load_renderer(plan, device)
    examples = tokenized_examples(tokenizer, prompts, references)

    def collate(batch):
        inputs, targets = zip(*batch)
        x = tokenizer.pad([{'input_ids': ids} for ids in inputs], return_tensors='pt')
        y = tokenizer.pad([{'input_ids': ids} for ids in targets], return_tensors='pt')
        x['labels'] = y.input_ids.masked_fill(y.attention_mask == 0, -100)
        return x

    dest = OUT/'renderer_t5_small'
    dest.mkdir(mode=0o700)
    write(dest/'start.json', {'plan_sha256': digest, 'job_id': os.environ['SLURM_JOB_ID'],
                             'training_rows': len(examples), 'trainable_parameters': sum(
                                 x.numel() for x in adapter_parameters(model).values())})
    opt = torch.optim.AdamW(adapter_parameters(model).values(), lr=plan['learning_rate'], weight_decay=.01)
    total = 0
    for epoch in range(1, plan['epochs']+1):
        model.train()
        order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(plan['seed']+epoch))
        summed = 0.
        for batch in DataLoader(examples, batch_size=plan['batch_size'], sampler=order.tolist(), collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            loss = model(**batch, use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
            if total == 0:
                assert any(p.grad is not None and torch.count_nonzero(p.grad).item()
                           for p in adapter_parameters(model).values())
            torch.nn.utils.clip_grad_norm_(adapter_parameters(model).values(), 1., error_if_nonfinite=True)
            opt.step()
            total += 1
            summed += float(loss.detach()) * len(batch['labels'])
            if total == 1 or total % 100 == 0:
                print(f'renderer optimizer_update={total} epoch={epoch} loss={loss.item():.6f}', flush=True)
        checkpoint = dest/f'adapter_epoch_{epoch:03d}.pt'
        atomic_checkpoint({'plan_sha256': digest, 'epoch': epoch, 'updates': total,
                           'adapter': {k: p.detach().cpu() for k,p in adapter_parameters(model).items()}}, checkpoint)
        write(dest/f'epoch_{epoch:03d}.json', {'train_loss': summed/len(examples), 'updates': total,
                                               'adapter_sha256': sha(checkpoint)})
    write(dest/'complete.json', {'status': 'COMPLETED_TRAIN_ONLY_SENTENCE_RENDERER', 'epochs': plan['epochs'],
                                'plan_sha256': digest, 'updates': total, 'validation_opened': False})


@torch.inference_mode()
def generate_sentence_panels(plan, digest, unit_panel):
    """Render only precomputed model units, in identical prompt format for all controls."""
    renderer = OUT/'renderer_t5_small'
    complete = read(renderer/'complete.json')
    assert complete['plan_sha256'] == digest and complete['epochs'] == plan['epochs']
    path = renderer/f"adapter_epoch_{plan['epochs']:03d}.pt"
    assert sha(path) == read(renderer/f"epoch_{plan['epochs']:03d}.json")['adapter_sha256']
    weights = torch.load(path, map_location='cpu', weights_only=True)
    assert weights['plan_sha256'] == digest
    vocab_path = OUT/'training_units.unembedded.json'
    assert sha(vocab_path) == plan['inventory_sha256']
    vocabulary = read(vocab_path)['ordered_units']
    torch.set_num_threads(4)
    tokenizer, model = load_renderer(plan, torch.device('cpu'))
    params = adapter_parameters(model)
    assert set(params) == set(weights['adapter'])
    for key, tensor in weights['adapter'].items():
        params[key].copy_(tensor)
    model.eval()
    conditions = ('matched','duration','shuffled','training_frequency','absent')
    assert set(unit_panel) == set(conditions)
    lengths = {len(unit_panel[condition]) for condition in conditions}
    assert len(lengths) == 1 and next(iter(lengths)) > 0
    prompts = {}
    for condition in conditions:
        prompts[condition] = []
        for ids in unit_panel[condition]:
            assert len(ids) <= plan['concept_slot_cap'] and all(type(i) is int and 0 <= i < len(vocabulary) for i in ids)
            prompts[condition].append(reconstruction_prompt([vocabulary[i] for i in ids]))
    unique = list(dict.fromkeys(prompt for rows in prompts.values() for prompt in rows))
    generated = {}
    for left in range(0, len(unique), 16):
        batch = unique[left:left+16]
        x = tokenizer(batch, padding=True, return_tensors='pt')
        values = model.generate(**x, do_sample=False, num_beams=1, max_new_tokens=64)
        generated.update(zip(batch, tokenizer.batch_decode(values, skip_special_tokens=True)))
    return {k:[generated[p] for p in rows] for k,rows in prompts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train','render'))
    parser.add_argument('digest')
    parser.add_argument('--units', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    assert ROOT.cwd() == ROOT and sha(PLAN) == args.digest and os.environ['SLURM_JOB_ID'].isdecimal()
    os.umask(0o077)
    plan = read(PLAN)
    assert sha(Path(__file__)) == plan['worker_sha256']
    if args.action == 'train':
        train(plan,args.digest)
    else:
        assert args.units is not None and args.out is not None
        outputs = generate_sentence_panels(plan,args.digest,read(args.units))
        write(args.out, {'renderer_plan_sha256': args.digest, 'unit_panel_sha256': sha(args.units), 'outputs': outputs})


if __name__ == '__main__':
    main()
