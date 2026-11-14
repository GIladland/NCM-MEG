#!/usr/bin/env python3
"""Fresh-XSum three-arm study using a hash-bound, unchanged trainer kernel."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]

def build_source():
    path=ROOT/'scripts/train_content_word_auxiliary.py';s=path.read_text()
    def replace(old,new):
        nonlocal s
        if s.count(old)!=1:raise ValueError('Trainer kernel site changed: '+old[:80])
        s=s.replace(old,new)
    replace('from validate_content_word_auxiliary import validate',
        'from validate_joint_lexical import validate\nfrom brainncm.joint_lexical_objective import PairedWordHead, make_targets, training_step, LocalGateRun, paired_validation_epoch_row\nvalidation_epoch_row = paired_validation_epoch_row')
    begin=s.index('    parent = Path(m["parents"]["ncm034_epoch20"]["path"])')
    end=s.index('    for q in tk.vqvae.parameters()',begin)
    s=s[:begin]+'    # Released XSum net/VQ and a fresh bridge ONLY; no fitted local parent.\n'+s[end:]
    replace('    held_indices = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64)',
        '    held_indices = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64) if stage.startswith("3-") else None')
    replace('    content_targets = word_targets(train.sentences, vocabulary)\n    content_head = ContentWordHead(len(vocabulary)).to(device)',
        '    all_vocabulary = vocabulary_record["all_words"] if m["objective"]["all_word_weight"] else []\n    content_targets = make_targets(train.sentences, vocabulary, all_vocabulary)\n    content_head = PairedWordHead(len(vocabulary), len(all_vocabulary)).to(device)')
    begin=s.index('    import wandb\n');end=s.index('    print("W&B: "',begin)
    original=s[begin:end]
    # Import/init W&B only after fitted gates, for the actual full-training arm.
    s=s[:begin]+'    if stage.startswith("3-"):\n'+''.join('    '+line+'\n' for line in original.rstrip().splitlines())+'    else:\n        run = LocalGateRun()\n'+s[end:]
    replace('    print("W&B: " + run.url, flush=True)','    print(("W&B: " if stage.startswith("3-") else "Local gate: ") + run.url, flush=True)')
    replace('"content_word_auxiliary_weight":.20, "schema":m["wandb"]["schema"]','"objective":m["objective"], "schema":m["wandb"]["schema"]')
    begin=s.index('            signals=signals.to(device,non_blocking=True);');end=s.index('            norms={',begin)
    s=s[:begin]+'''            loss,code,cosine,cont,lexical = training_step(conformer=conformer,net=net,bridge=bridge,head=content_head,
                signals=signals,target_ada=target_ada,positions=positions,lengths=lengths,
                train_codes=train_codes,targets=content_targets,domain_ids=train_domain_ids,condition=condition,
                tk=tk,optimizer_spec=m['optimizer'],objective=m['objective'],inputs_from_codes=inputs_from_codes,
                forward=forward_with_soft_prefix,contrastive=contrastive,device=device)
'''+s[end:]
    replace('"train/content_word_presence":float(lexical),"train/epoch":epoch}',
        '"train/lexical_auxiliary":float(lexical),"train/epoch":epoch,**content_head.last_losses}')
    replace('"word_vocabulary":vocabulary,"lexical_grad_seen":lexical_grad_seen,',
        '"word_vocabulary":vocabulary,"all_word_vocabulary":all_vocabulary,"lexical_grad_seen":lexical_grad_seen,')
    replace('        if state["word_vocabulary"] != vocabulary: raise ValueError("vocabulary lineage mismatch")',
        '        if state["word_vocabulary"] != vocabulary or state["all_word_vocabulary"] != all_vocabulary: raise ValueError("vocabulary lineage mismatch")')
    replace('"word_vocabulary":vocabulary,"update":update}',
        '"word_vocabulary":vocabulary,"all_word_vocabulary":all_vocabulary,"update":update}')
    replace('"text_overlap_audit":m["data"]["text_overlap_audit"],',
        '"text_overlap_audit":m["data"]["text_overlap_audit"],"initialization_exposure":m["initialization"],')
    if 'saved_parent' in s or 'ncm034_epoch20' in s:raise ValueError('Forbidden fitted initialization remains')
    compile(s,str(path),'exec');return s

def main():
    p=argparse.ArgumentParser();p.add_argument('--build-only',action='store_true');a,rest=p.parse_known_args()
    source=build_source()
    if a.build_only:print('VALID fresh-XSum kernel; no fitted-parent loading, no gate W&B initialization');return
    ns={'__name__':'joint_lexical_runtime','__file__':str(Path(__file__).resolve())}
    exec(compile(source,str(ROOT/'scripts/train_content_word_auxiliary.py'),'exec'),ns)
    sys.argv=[str(Path(__file__).resolve()),*rest];ns['main']()
if __name__=='__main__':main()
