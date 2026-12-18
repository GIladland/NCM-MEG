"""Frozen autoregressive T5 comparison on the same 1,220 Sherlock8 crops."""
import gzip
import json
import os
from pathlib import Path
import sys

import evaluate_t5_held_recordings_20261215 as prior
from brainmosaic_sherlock_chunks import LazySignals
from brainncm.t5_equal12_runtime_20261202 import Models
from evaluate_scaling_shortspan_holdout_20261215 import ASSET, OUT as SCALE_OUT, summarize

OUT = prior.ROOT / 'campaign-status/autoregressive_t5_sh8_shortspans_20261215'
GROUP = '0:6:Sherlock8:1'


def main():
    lock = prior.read(Path(sys.argv[1]), sys.argv[2])
    prior.require(prior.sha(Path(__file__)) == lock['worker_sha256'], 'Worker changed')
    prior.require(os.environ.get('SLURM_JOB_ID') and not prior.torch.cuda.is_available(),
                  'Expected CPU job')
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    receipt = prior.read(ASSET/'preparation_receipt.json',lock['preparation_receipt_sha256'])
    for name, digest in receipt['file_sha256'].items():
        prior.require(prior.sha(ASSET/name) == digest, 'Panel asset changed')
    with gzip.open(ASSET/'shortspans.jsonl.gz','rt') as stream:
        rows = [json.loads(line) for line in stream]
    refs = [r['exact_text'] for r in rows]
    groups = [r['group'] for r in rows]
    maps = prior.read(ASSET/'controls.json')
    ids = [i for i,g in enumerate(groups) if g == GROUP]
    prior.require(len(ids)==1220 and len(rows)==1648, 'Sherlock8 population changed')
    original = prior.read(SCALE_OUT/'private_panel.json',lock['66k_panel_sha256'])
    prior.require(original['targets']==refs and original['groups']==groups
                  and original['maps']==maps,'66k paired targets or controls changed')
    positions = {i:j for j,i in enumerate(ids)}
    donor = {c:[positions[maps[c][i]] for i in ids] for c in ('circular','shuffled','duration_matched')}
    for mapping in donor.values():
        prior.require(sorted(mapping)==list(range(len(ids))) and
                      all(i!=j for i,j in enumerate(mapping)),'Invalid Sherlock8 donors')

    manifest, checkpoint, archived = prior.bind(lock['checkpoint'])
    asset = Path(manifest['data_root'])
    ready = prior.read(asset/'READY.json',manifest['asset_ready_sha256'])
    norm = prior.read(asset/'train/signals.json',ready['files']['train/signals.json'])
    spec = prior.read(ASSET/'signals.json')
    prior.require(len(spec['rows'])==len(rows) and all(
        all(a[k]==b[k] for k in ('group','h5','start_sample','end_sample'))
        for a,b in zip(rows,spec['rows'])),'Crop order changed')
    prior.require(all(spec[k]==norm[k] for k in ('channel_means','channel_stds',
                                                   'sample_frequency','padded_samples')),
                  'Training normalization differs')
    prior.torch.set_num_threads(4)
    prior.configure()
    prior.set_seed(lock['checkpoint']['seed'])
    vocab=prior.read(asset/'vocabulary.json',ready['files']['vocabulary.json'])['words']
    model=Models(manifest['family'],lock['checkpoint']['seed'],prior.ROOT,vocab,prior.torch.device('cpu'))
    state=prior.torch.load(checkpoint,map_location='cpu',weights_only=False)['models']
    prior.require(prior.model_hash(state)==lock['checkpoint']['model_state_sha256'],'Weights changed')
    prior.load_model_state_exact(model,state)
    del state
    for module in model.modules:
        module.eval().requires_grad_(False)

    def decode(reader, indices):
        x=prior.torch.stack([prior.torch.as_tensor(reader[i],dtype=prior.torch.float32) for i in indices])
        sizes=[reader.rows[i]['end_sample']-reader.rows[i]['start_sample'] for i in indices]
        return model.generate(model.predict(x,sizes).cpu(),profile='native')

    with prior.torch.inference_mode():
        dev_path=asset/'validation/signals.json'
        prior.require(prior.sha(dev_path)==ready['files']['validation/signals.json'],'Validation changed')
        dev=LazySignals(dev_path,max_cache_gb=0)
        for start in (0,lock['checkpoint']['replay_second_start']):
            prior.require(decode(dev,range(start,start+8))==archived['outputs']['matched'][start:start+8],
                          'Archived T5 development predictions differ')
        print('DEVELOPMENT_REPLAY_PASSED',flush=True)
        held=LazySignals(ASSET/'signals.json',max_cache_gb=0)
        matched=[]
        for start in range(0,len(ids),8):
            matched.extend(decode(held,ids[start:start+8]))
            if len(matched)%128==0 or len(matched)==len(ids):
                prior.write(OUT/'progress.json',{'decoded_rows':len(matched),'rows':len(ids)})
    outputs={'matched':matched,**{c:[matched[j] for j in m] for c,m in donor.items()}}
    for c in ('absent','mean_prediction','frequency_prior'):
        prior.require(len(set(archived['outputs'][c]))==1,'Archived baseline is not constant')
        outputs[c]=[archived['outputs'][c][0]]*len(ids)
    references=[refs[i] for i in ids]
    scores=summarize(outputs,references)
    prior.write(OUT/'private_panel.json',{'targets':references,'outputs':outputs,'group':GROUP,'control_maps':donor})
    prior.write(OUT/'aggregate.json',{'status':'COMPLETED_T5_SH8_SHORTSPANS','rows':len(ids),'group':GROUP,
        'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sys.argv[2],'development_replay_rows':16,
        'checkpoint':lock['checkpoint'],'optimizer_updates':0,'metrics':scores})


if __name__=='__main__':
    main()
