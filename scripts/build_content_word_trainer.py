"""Generate the new trainer from its unchanged, hash-bound predecessor."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def build():
    old=(ROOT/'scripts/train_dataset_indicator.py').read_text()
    main=old[old.index('def main() -> None:'):]
    def replace(a,b,count=1):
        nonlocal main
        if main.count(a)!=count: raise ValueError(f'template changed: {a[:80]}')
        main=main.replace(a,b)
    replace('    p.add_argument("--moth-assets", type=Path, required=True)\n','')
    replace('    indicator_enabled = m["conditioning"]["dataset_indicator"]','    indicator_enabled = False')
    replace('    evaluate = indicator_evaluate if indicator_enabled else baseline_evaluate','    evaluate = baseline_evaluate')
    replace('        return append_domain(predicted, ids.to(predicted.device)) if indicator_enabled else predicted','        return predicted')
    replace('"dataset_indicator":indicator_enabled, "schema":m["wandb"]["schema"]','"content_word_auxiliary_weight":.20, "schema":m["wandb"]["schema"]')
    replace('''            if indicator_enabled:
                grad=bridge.dataset_bias.grad
                if grad is None or not torch.isfinite(grad).all() or float(grad.norm()) <= 0:
                    raise FloatingPointError("dataset-indicator gradient is missing or invalid")
''','')
    replace('        tmp=resume_path.with_suffix(".tmp.pt")\n','')
    main=main.replace('-mixed-training-', '-content-word-')
    start=main.index('    sherlock_indices = ')
    end=main.index('    held94_positions = ',start)
    main=main[:start]+'''    indices = np.asarray(np.load(a.stage0_dir / f"{selection}_indices.npy"), dtype=np.int64)
    held_indices = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64)
    train = RawRows(a.assets_dir, indices)
    held = RawRows(a.assets_dir, held_indices) if stage.startswith("3-") else None
'''+main[end:]
    replace('    train_domain_ids = torch.tensor([0] * len(sherlock_indices) + [1] * len(moth_indices))',
            '    train_domain_ids = torch.zeros(len(train), dtype=torch.long)')
    replace('    if indicator_enabled:\n        bridge = DatasetIndicatorPrefix(bridge).to(device)', '''    vocabulary_record = json.loads(Path(m["data"]["vocabulary_path"]).read_text())
    vocabulary = vocabulary_record["words"]
    content_targets = word_targets(train.sentences, vocabulary)
    content_head = ContentWordHead(len(vocabulary)).to(device)
    lexical_grad_seen = False''')
    replace('"ncm": list(net.parameters())}', '"ncm": list(net.parameters()), "content_head": list(content_head.parameters())}')
    replace('        {"params": groups["ncm"], "lr": float(m["optimizer"]["ncm_learning_rate"])},',
            '        {"params": groups["ncm"], "lr": float(m["optimizer"]["ncm_learning_rate"])},\n        {"params": groups["content_head"], "lr": float(m["optimizer"]["bridge_learning_rate"])},')
    replace('        held_history=state["held_history"]', '''        held_history=state["held_history"]
        if state["word_vocabulary"] != vocabulary: raise ValueError("vocabulary lineage mismatch")
        content_head.load_state_dict(state["content_head"])
        lexical_grad_seen = state["lexical_grad_seen"]''')
    replace('    def save_resume():', '''    if stage.startswith("3-") and segment_end_update > 5000:
        previous = segment_end_update - 5000
        marker = a.output_dir / f"SEGMENT_{previous:06d}.json"
        if not a.resume or not marker.is_file(): raise ValueError("missing previous full-state segment")
        record = json.loads(marker.read_text())
        if record["manifest_sha256"] != manifest_hash or record["updates_completed"] != previous or not previous <= update <= segment_end_update:
            raise ValueError("full-state segment lineage mismatch")

    def save_resume():''')
    replace('"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"update":update,',
            '"content_head":content_head.state_dict(),"word_vocabulary":vocabulary,"lexical_grad_seen":lexical_grad_seen,\n            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"update":update,')
    replace('            loss=code+float(m["optimizer"]["semantic_cosine_weight"])*cosine+float(m["optimizer"]["semantic_contrastive_weight"])*cont', '''            lexical = balanced_presence_loss(content_head(prefix), content_targets[positions].to(device), ~drop)
            loss=code+float(m["optimizer"]["semantic_cosine_weight"])*cosine+float(m["optimizer"]["semantic_contrastive_weight"])*cont+.20*lexical''')
    replace('            if any(not math.isfinite(v) or v<=0 for v in norms.values()): raise FloatingPointError(norms)', '''            if any(not math.isfinite(v) or (v<=0 and k!="content_head") for k,v in norms.items()): raise FloatingPointError(norms)
            lexical_grad_seen = lexical_grad_seen or norms["content_head"] > 0''')
    replace('"train/contrastive":float(cont),"train/epoch":epoch}',
            '"train/contrastive":float(cont),"train/content_word_presence":float(lexical),"train/epoch":epoch}')
    replace('"contrastive":float(cont)}', '"contrastive":float(cont),"content_word_presence":float(lexical)}')
    replace('        torch.save({"manifest_sha256":manifest_hash', '        atomic_checkpoint({"manifest_sha256":manifest_hash')
    replace('},tmp); tmp.replace(resume_path)', '},resume_path)')
    replace('        reloaded=torch.load(resume_path,map_location="cpu",weights_only=False)', '''        if not lexical_grad_seen: raise AssertionError("no observed lexical-head gradient")
        reloaded=torch.load(resume_path,map_location="cpu",weights_only=False)
        content_head.load_state_dict(reloaded["content_head"])''')
    replace('"vqvae":tk.vqvae.state_dict(),"update":update}',
            '"vqvae":tk.vqvae.state_dict(),"content_head":content_head.state_dict(),"word_vocabulary":vocabulary,"update":update}')
    header='''#!/usr/bin/env python3
"""Registered Sherlock-only content-word auxiliary arm; target words are labels only."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'vendor/ncm')]
from train_dataset_indicator import (RawRows, FixedOrderSampler, collate, contrastive,
    predict_dataset, bootstrap_margin, slice_panel, sha256)
from audit_legacy56_corpus import atomic_json
from train_capacity import frequency_baseline, load_models, make_token_ids, set_seed
from train_validation_pilot import encode_codes, evaluate as baseline_evaluate, inputs_from_codes
from brainncm.soft_prefix import forward_with_soft_prefix
from brainncm.collapse_diagnostics import collapse_diagnostics
from brainncm.generation_diagnostics import secondary_metrics
from brainncm.wandb_validation_contract import define_run_metrics, gate_summary, validation_epoch_row
from brainncm.content_word_auxiliary import ContentWordHead, word_targets, balanced_presence_loss
from brainncm.checkpoint_io import atomic_checkpoint
from validate_content_word_auxiliary import validate

'''
    return header+main

if __name__=='__main__':
    print('*** Begin Patch\n*** Add File: '+str(ROOT/'scripts/train_content_word_auxiliary.py'))
    print('\n'.join('+'+line for line in build().splitlines()))
    print('*** End Patch')
