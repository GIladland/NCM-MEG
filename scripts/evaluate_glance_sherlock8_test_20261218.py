"""Score the frozen lowest-training-loss GLANCE checkpoint on the Sherlock 8 test banks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from admit_glance_sherlock_proof_20261217 import IB2T, ROOT, read, sha, write
from prepare_glance_sherlock8_test_20261218 import OUT, holdout, plan_identity

sys.path.insert(0, str(IB2T/'src'))
sys.path.insert(0, str(IB2T/'scripts'))


def bound_banks(plan, identity):
    receipt = read(OUT/'test_bank_receipt.json')
    path = OUT/'banks.private.json'
    assert receipt['plan_sha256'] == identity and sha(path) == receipt['banks_file_sha256']
    banks = read(path)
    rows, positions, signals = holdout(plan)
    assert positions == banks['original_positions']
    return receipt, banks, rows, signals


def encode(stage, output, receipt, banks, rows):
    """Create test candidate text features offline with the exact published Gemma model."""
    import numpy as np
    import torch
    from ib2t.glance_text import FrozenEmbeddingGemma
    from materialize_glance_sherlock_text_20261212 import TEXT_TORCH_VERSION, audit_attention, publisher_path

    assert torch.__version__.split('+')[0] == TEXT_TORCH_VERSION
    torch.set_num_threads(4)
    stage = publisher_path(stage, True)
    publisher_file = stage/'receipt.json'
    assert sha(publisher_file) == '5ae6b75c2e8a3b17b47442fbbdc75a80af51553620efb561450f0196589362ed'
    publisher = read(publisher_file)
    encoder = FrozenEmbeddingGemma(stage/'model',publisher['publisher_file_sha256'])
    attention = audit_attention(encoder)
    texts = [rows[i]['exact_text'] for i in banks['fixed_positions']]
    features = encoder.encode(texts)
    word_offsets = np.cumsum([0,*(len(row) for row in features.words)])
    with output.open('xb') as stream:
        np.savez(stream,row_ids=np.asarray(banks['row_ids']),
                 sentence=features.sentence.numpy(),word_values=torch.cat(features.words).numpy(),
                 word_offsets=word_offsets)
    record = {'bank_sha256':receipt['banks_file_sha256'],'tensors_sha256':sha(output),
              'publisher_receipt_sha256':sha(publisher_file),'attention':attention}
    write(output.with_suffix('.json'),record)
    print({'encoded_rows':len(texts),'test_references_transmitted':False},flush=True)


def score(features_path, receipt, banks, signals):
    """Evaluate on CPUs after the training-loss choice is sealed."""
    import numpy as np
    import torch
    import glance_sherlock_full_20261212 as worker
    from brainmosaic_sherlock_chunks import LazySignals
    from ib2t.glance import SherlockGlance
    from ib2t.glance_evaluation import FixedEvaluation, evaluate_fixed
    from ib2t.glance_retrieval import CandidatePanel, CandidateQuery

    selected = read(OUT/'glance_selection.json')
    assert selected['terminal_status'] in {'LOSS_PLATEAU','BUDGET_REACHED_WITHOUT_PLATEAU'}
    model_path = Path(selected['model_path'])
    assert sha(model_path) == selected['model_sha256']
    saved = torch.load(model_path,map_location='cpu',weights_only=True)
    assert saved['plan_sha256'] == selected['training_plan_sha256'] and saved['epoch'] == selected['epoch']
    features_ref = read(features_path.with_suffix('.json'))
    assert features_ref['bank_sha256'] == receipt['banks_file_sha256']
    assert sha(features_path) == features_ref['tensors_sha256']
    with np.load(features_path,allow_pickle=False) as archive:
        assert archive['row_ids'].tolist() == banks['row_ids']
        sentence = torch.from_numpy(archive['sentence'])
        tokens = torch.from_numpy(archive['word_values'])
        offsets = archive['word_offsets']
        token_arrays = tuple(tokens[i:j] for i,j in zip(offsets[:-1],offsets[1:]))
    # Reuse the training-only sentence centering vector, never a test mean.
    source = IB2T/'artifacts/glance_sherlock_text_cache_20261212/training.json'
    assert sha(source) == 'd78705eb08a25296384848d7a8745dc7b8008509c05056091a034f2e71133b0b'
    ref = read(source)['tensors']
    tensor_path = IB2T/ref['path']
    assert sha(tensor_path) == ref['sha256']
    with np.load(tensor_path,allow_pickle=False) as archive:
        center = torch.from_numpy(archive['training_mean'])
    torch.set_num_threads(4)
    model = SherlockGlance(seed=84)
    model.load_state_dict(saved['model'],strict=True)
    model.eval()
    panels = []
    for name in ('standard','duration_matched'):
        item = banks['candidate_panels'][name]
        panels.append(CandidatePanel(**{**item,'queries':tuple(CandidateQuery(**q) for q in item['queries'])}))
    binding = FixedEvaluation(tuple(banks['row_ids']),tuple(q.recording for q in panels[0].queries),
                              tuple(panels),tuple(receipt['bank_sha256'][p.protocol] for p in panels),
                              tuple(tuple(banks['donors'][name]) for name in ('circular','shuffled','duration_matched')),
                              receipt['banks_file_sha256'])
    with torch.inference_mode():
        # The raw crops and physical normalization remain resident on ARC.
        spec = dict(signals,**banks['classic_train_normalizer'])
        import tempfile
        with tempfile.TemporaryDirectory(prefix='glance-test-crops-') as tmp:
            path = Path(tmp)/'signals.json'
            path.write_text(json.dumps(spec))
            reader = LazySignals(path,max_cache_gb=0)
            chunks = []
            fixed = banks['fixed_positions']
            for left in range(0,len(fixed),8):
                ids = fixed[left:left+8]
                signal = torch.from_numpy(np.stack([reader[i][:,:343] for i in ids])).float()
                chunks.append(model.encode_brain(signal,torch.full((len(ids),),343)))
            brain = tuple(torch.cat(parts) for parts in zip(*chunks))
        labels = worker.Labels(sentence,token_arrays,center)
        words, mask = worker._pad_words(labels,list(range(len(sentence))),torch.device('cpu'))
        text = model.encode_text(sentence,words,mask,center)
        absent = model.encode_brain(torch.zeros(1,306,343),torch.tensor([343]))
        result = evaluate_fixed(model,binding,brain,text,brain_row_ids=binding.row_ids,
                                candidate_row_ids=binding.row_ids,absent_brain=absent)
    result.pop('archived_variable_window_NCM',None)
    result.pop('development_queries',None)
    result.pop('held_out_final_opened',None)
    result.update(population='Sherlock8 retrospective recording-held-out common fixed-window retrieval',
                  checkpoint=selected,test_queries=len(banks['row_ids']),test_selection_used=False,
                  optimizer_updates=0)
    write(OUT/'glance_holdout_aggregate.json',result)
    print({name:data['score_routes']['combined']['conditions']['matched']['all_queries']
           for name,data in result['candidate_panels'].items()},flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('encode','score'))
    parser.add_argument('--features',required=True,type=Path)
    parser.add_argument('--publisher-stage',type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    assert ROOT.cwd()==ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    plan,identity=plan_identity()
    receipt,banks,rows,signals=bound_banks(plan,identity)
    if args.action=='encode':
        assert args.publisher_stage is not None and (OUT/'glance_selection.json').is_file()
        encode(args.publisher_stage,args.features,receipt,banks,rows)
    else:
        score(args.features,receipt,banks,signals)
