"""Decode preselected T5 NCM or BrainMOSAIC checkpoints on the fixed Sherlock 8 panel."""

import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import evaluate_t5_held_recordings_20261215 as prior
from brainmosaic_sherlock_chunks import LazySignals
from evaluate_scaling_shortspan_holdout_20261215 import summarize
from prepare_glance_sherlock8_test_20261218 import ASSET, OUT, holdout, plan_identity


def normalized_signals(manifest, signals):
    asset = Path(manifest['data_root'])
    ready = prior.read(asset/'READY.json', manifest['asset_ready_sha256'])
    original = prior.read(asset/'train/signals.json', ready['files']['train/signals.json'])
    names = ('channel_means','channel_stds','padded_samples','sample_frequency')
    assert set(names).issubset(original)
    return {**signals,**{k:original[k] for k in names}}


def donors_for(positions):
    receipt = prior.read(ASSET/'preparation_receipt.json')
    maps = prior.read(ASSET/'controls.json',receipt['file_sha256']['controls.json'])
    to_local = {p:i for i,p in enumerate(positions)}
    result = {name:[to_local[maps[name][i]] for i in positions] for name in ('circular','shuffled','duration_matched')}
    for mapping in result.values():
        assert sorted(mapping)==list(range(len(positions))) and all(i!=j for i,j in enumerate(mapping))
    return result


def save_report(key, outputs, refs, identity, checkpoint, artifact_hashes):
    root = OUT/key
    prior.write(root/'private_panel.json', {'plan_sha256':identity,'checkpoint':checkpoint,
                                             'outputs':outputs,'targets':refs})
    stats = summarize(outputs,refs)
    result = {'status':'COMPLETED_RETROSPECTIVE_SHERLOCK8_GENERATION','checkpoint':checkpoint,
              'test_rows':len(refs),'plan_sha256':identity,'metrics':stats,'optimizer_updates':0,
              'artifacts':artifact_hashes}
    prior.write(root/'aggregate.json',result)
    print(json.dumps(result),flush=True)


def ncm(index, rows, positions, signals, identity, plan):
    from brainncm.ada8_t5seq12_temp16_20261205 import Models

    source = Path('experiment-plans/t5_held_recordings_20261215.json')
    assert prior.sha(source)=='863031b4d409e9437c5fc60987e854c7f91473b96ae36948262b8a32dda88a25'
    cell = prior.read(source)['checkpoints'][index]
    assert cell['experiment'] in ('NCM-520','NCM-523','NCM-526')
    manifest,path,archive = prior.bind(cell)
    scratch_signals = normalized_signals(manifest,signals)
    if not (OUT/cell['experiment']).is_dir():
        (OUT/cell['experiment']).mkdir(mode=0o700)
    torch.set_num_threads(4)
    prior.configure()
    prior.set_seed(cell['seed'])
    folder = Path(manifest['data_root'])
    ready = prior.read(folder/'READY.json',manifest['asset_ready_sha256'])
    vocab = prior.read(folder/'vocabulary.json',ready['files']['vocabulary.json'])['words']
    model = Models(manifest['family'],cell['seed'],prior.ROOT,vocab,torch.device('cpu'))
    weights = torch.load(path,map_location='cpu',weights_only=False)['models']
    assert prior.model_hash(weights)==cell['model_state_sha256']
    prior.load_model_state_exact(model,weights)
    del weights
    for module in [*model.modules, model.vq]:
        module.eval().requires_grad_(False)

    def predict(reader, indices):
        batch = torch.as_tensor(np.stack([reader[i] for i in indices]),dtype=torch.float32)
        lengths=[reader.rows[i]['end_sample']-reader.rows[i]['start_sample'] for i in indices]
        return model.generate(model.predict(batch,lengths).cpu(),profile='native')

    with torch.inference_mode(), tempfile.TemporaryDirectory(prefix='ncm-sh8-test-') as tmp:
        dev_path = folder/'validation/signals.json'
        assert prior.sha(dev_path)==ready['files']['validation/signals.json']
        dev = LazySignals(dev_path,max_cache_gb=0)
        for start in (0,128):
            assert predict(dev,list(range(start,start+8)))==archive['outputs']['matched'][start:start+8]
        spec = Path(tmp)/'signals.json'
        spec.write_text(json.dumps(scratch_signals))
        reader = LazySignals(spec,max_cache_gb=0)
        matched=[]
        for start in range(0,len(positions),8):
            matched.extend(predict(reader,positions[start:start+8]))
            if len(matched)%128==0 or len(matched)==len(positions):
                print(f"{cell['experiment']} decoded {len(matched)}/{len(positions)}",flush=True)
    donor = donors_for(positions)
    outputs = {'matched':matched,**{name:[matched[i] for i in mapping] for name,mapping in donor.items()}}
    for name in ('absent','mean_prediction','frequency_prior'):
        assert len(set(archive['outputs'][name]))==1
        outputs[name]=[archive['outputs'][name][0]]*len(matched)
    save_report(cell['experiment'],outputs,[rows[i]['exact_text'] for i in positions],identity,cell,
                {'checkpoint_sha256':prior.sha(path)})


@torch.inference_mode()
def brainmosaic(rows, positions, signals, identity):
    from train_brainmosaic_sherlock11k_20261218 import ConceptModel, predict_units, BANK
    from train_brainmosaic_renderer_20261218 import generate_sentence_panels, PLAN as RENDERER_PLAN

    out = prior.ROOT/'campaign-status/brainmosaic_sherlock11k_20261218'
    manifest = prior.read(prior.ROOT/'experiment-manifests/NCM-520.json')
    fit_plan=prior.ROOT/'experiment-plans/brainmosaic_sherlock11k_fit_20261218.json'
    fitting=prior.read(fit_plan)
    completed=prior.read(out/'fit/complete.json')
    assert completed['status']=='COMPLETED_CONCEPT_PILOT' and completed['epochs']==fitting['epochs']==4
    saved=out/'fit/epoch_004.pt'
    assert prior.sha(saved)==prior.read(out/'fit/epoch_004.json')['checkpoint_sha256']
    checkpoint=torch.load(saved,map_location='cpu',weights_only=True)
    assert checkpoint['plan_sha256']==prior.sha(fit_plan)
    assert prior.sha(BANK)==prior.read(out/'fit_preflight.json')['bank_sha256']
    dictionary=torch.load(BANK,map_location='cpu',weights_only=True)['vectors']
    model=ConceptModel(fitting['seed'],fitting['slots']).eval()
    model.load_state_dict(checkpoint['models'],strict=True)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix='brainmosaic-sh8-test-') as tmp:
        path=Path(tmp)/'signals.json'
        path.write_text(json.dumps(normalized_signals(manifest,signals)))
        reader=LazySignals(path,max_cache_gb=0)
        matched=[]
        for left in range(0,len(positions),16):
            indices=positions[left:left+16]
            batch=torch.as_tensor(np.stack([reader[i] for i in indices]),dtype=torch.float32)
            lengths=[reader.rows[i]['end_sample']-reader.rows[i]['start_sample'] for i in indices]
            vectors, presence=model(batch,lengths)
            matched.extend(predict_units(vectors,presence,dictionary))
    donors=donors_for(positions)
    inventory=prior.read(out/'training_units.unembedded.json')
    frequency=sorted(range(len(inventory['ordered_units'])),key=lambda i:(-inventory['unit_document_counts'][i],i))
    panel={'matched':matched,'duration':[matched[i] for i in donors['duration_matched']],
           'shuffled':[matched[i] for i in donors['shuffled']],
           'training_frequency':[frequency[:len(unit_ids)] for unit_ids in matched],
           'absent':[[] for _ in matched]}
    renderer_identity=prior.sha(RENDERER_PLAN)
    sentence=generate_sentence_panels(prior.read(RENDERER_PLAN),renderer_identity,panel)
    sentence['duration_matched']=sentence.pop('duration')
    (OUT/'BrainMOSAIC').mkdir(mode=0o700)
    save_report('BrainMOSAIC',sentence,[rows[i]['exact_text'] for i in positions],identity,
                {'concept_epoch':4,'renderer_epoch':2},
                {'concept_checkpoint_sha256':prior.sha(saved),'renderer_plan_sha256':renderer_identity})


if __name__ == '__main__':
    assert prior.ROOT.cwd()==prior.ROOT and os.environ['SLURM_JOB_ID'].isdecimal()
    assert not torch.cuda.is_available()
    os.umask(0o077)
    plan,identity=plan_identity()
    rows,positions,signals=holdout(plan)
    if sys.argv[1]=='ncm':
        index=int(os.environ['SLURM_ARRAY_TASK_ID'])
        assert 0<=index<=2
        ncm(index,rows,positions,signals,identity,plan)
    else:
        assert sys.argv[1]=='brainmosaic'
        brainmosaic(rows,positions,signals,identity)
