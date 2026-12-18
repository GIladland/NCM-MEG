"""Frozen 66k inference on the re-segmented ARC holdout."""
import gzip
import json
import os
from pathlib import Path
import sys

import evaluate_t5_held_recordings_20261215 as prior
from brainmosaic_sherlock_chunks import LazySignals
from brainncm.ada8_t5seq12_temp16_20261205 import Models
from brainncm.content_words_relational_v2 import content_overlap_metrics
from brainncm.generation_diagnostics import secondary_metrics

ASSET = prior.ROOT / 'artifacts/sherlock_shortspans_scaling_holdout_20261215'
OUT = prior.ROOT / 'campaign-status/scaling_shortspan_holdout_20261215_decode'


def summarize(outputs, refs):
    secondary = secondary_metrics(outputs, refs)
    result = {}
    for condition, values in outputs.items():
        content = content_overlap_metrics(values, refs)
        result[condition] = {
            'content_f1': content['f1'],
            'content_hit_rows': sum(bool(row['overlap_counts']) for row in content['per_sample']),
            'all_word_f1': secondary[condition]['all_word_macro_f1'],
            'wer': secondary[condition]['wer'],
        }
    return result


def main():
    plan = Path(sys.argv[1])
    lock = prior.read(plan, sys.argv[2])
    prior.require(prior.sha(Path(__file__)) == lock['worker_sha256'], 'Inference worker changed')
    prior.require(os.environ.get('SLURM_JOB_ID') and not prior.torch.cuda.is_available(),
                  'Expected CPU allocation')
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    receipt = prior.read(ASSET / 'preparation_receipt.json', lock['preparation_receipt_sha256'])
    for name, digest in receipt['file_sha256'].items():
        prior.require(prior.sha(ASSET / name) == digest, 'Panel asset changed')
    manifest, checkpoint, archive = prior.bind(lock['checkpoint'])
    data = Path(manifest['data_root'])
    ready = prior.read(data / 'READY.json', manifest['asset_ready_sha256'])
    norm = prior.read(data / 'train/signals.json', ready['files']['train/signals.json'])
    spec = prior.read(ASSET / 'signals.json')
    with gzip.open(ASSET / 'shortspans.jsonl.gz','rt') as stream:
        rows = [json.loads(line) for line in stream]
    refs = [r['exact_text'] for r in rows]
    groups = [r['group'] for r in rows]
    prior.require(len(rows) == receipt['primary']['rows'] == 1648 and len(spec['rows']) == len(rows),
                  'Prepared main panel changed')
    prior.require(all(all(a[k] == b[k] for k in ('group','h5','start_sample','end_sample'))
                      for a,b in zip(rows,spec['rows'])), 'Crop identity changed')
    prior.require(all(spec[k] == norm[k] for k in ('channel_means','channel_stds',
                                                    'sample_frequency','padded_samples')),
                  'Frozen training normalizer changed')
    maps = prior.read(ASSET / 'controls.json')
    donor_conditions = ('shuffled','duration_matched','circular')
    for c in donor_conditions:
        prior.require(sorted(maps[c]) == list(range(len(rows))) and all(
            i != j and groups[i] == groups[j] for i,j in enumerate(maps[c])), 'Bad donor map')

    prior.torch.set_num_threads(4)
    prior.configure()
    prior.set_seed(lock['checkpoint']['seed'])
    vocab = prior.read(data / 'vocabulary.json', ready['files']['vocabulary.json'])['words']
    model = Models(manifest['family'], lock['checkpoint']['seed'], prior.ROOT, vocab,
                   prior.torch.device('cpu'))
    weights = prior.torch.load(checkpoint, map_location='cpu', weights_only=False)['models']
    prior.require(prior.model_hash(weights) == lock['checkpoint']['model_state_sha256'], 'Weights changed')
    prior.load_model_state_exact(model, weights)
    del weights
    for module in model.modules + [model.vq]:
        module.eval().requires_grad_(False)

    def decode(reader, start, end):
        x = prior.torch.stack([prior.torch.as_tensor(reader[i], dtype=prior.torch.float32)
                               for i in range(start,end)])
        lengths = [r['end_sample'] - r['start_sample'] for r in reader.rows[start:end]]
        return model.generate(model.predict(x,lengths).cpu(),profile='native')

    with prior.torch.inference_mode():
        dev_path = data / 'validation/signals.json'
        prior.require(prior.sha(dev_path) == ready['files']['validation/signals.json'], 'Validation changed')
        dev = LazySignals(dev_path, max_cache_gb=0)
        for start in (0,512):
            prior.require(decode(dev,start,start+8) == archive['outputs']['matched'][start:start+8],
                          'Frozen development replay differs')
        print('DEVELOPMENT_REPLAY_PASSED', flush=True)
        reader = LazySignals(ASSET / 'signals.json', max_cache_gb=0)
        matched = []
        for start in range(0,len(rows),8):
            matched.extend(decode(reader,start,min(start+8,len(rows))))
            if len(matched)%128 == 0 or len(matched)==len(rows):
                prior.write(OUT/'progress.json', {'job_id':os.environ['SLURM_JOB_ID'],
                                                  'decoded_rows':len(matched),'rows':len(rows)})
    outputs = {'matched':matched,**{c:[matched[j] for j in maps[c]] for c in donor_conditions}}
    for c in ('absent','mean_prediction','frequency_prior'):
        prior.require(len(set(archive['outputs'][c])) == 1, 'Archived baseline differs')
        outputs[c] = [archive['outputs'][c][0]] * len(rows)

    legacy = prior.read(prior.OUT/'NCM-539_signals.json', lock['legacy_signals_sha256'])['rows']
    exact = {(r['group'], r['start_sample'], r['end_sample']) for r in legacy}
    by_group = {g:[r for r in legacy if r['group']==g] for g in set(groups)}
    scopes = {'pooled':list(range(len(rows))),
              **{g:[i for i,row in enumerate(rows) if row['group']==g] for g in sorted(set(groups))},
              'same_crop_as_legacy':[i for i,r in enumerate(rows)
                                     if (r['group'],r['start_sample'],r['end_sample']) in exact],
              'overlaps_legacy_audio':[i for i,r in enumerate(rows) if any(
                  r['start_sample'] < old['end_sample'] and old['start_sample'] < r['speech_end_sample']
                  for old in by_group[r['group']])]}
    for key, receipt_key in [('same_crop_as_legacy','new_primary_same_crop_as_legacy'),
                             ('overlaps_legacy_audio','new_primary_overlapping_legacy_audio')]:
        prior.require(len(scopes[key]) == receipt[receipt_key], 'Legacy overlap count changed')
    prior.write(OUT/'private_panel.json', {'targets':refs,'groups':groups,'outputs':outputs,'maps':maps})
    scored = {scope: {'rows':len(ids),'metrics':summarize(
        {c:[out[i] for i in ids] for c,out in outputs.items()},[refs[i] for i in ids])}
        for scope,ids in scopes.items()}
    prior.write(OUT/'aggregate.json', {'status':'COMPLETED_SCALING_STYLE_HELD_EVALUATION',
        'job_id':os.environ['SLURM_JOB_ID'],'protocol_sha256':sys.argv[2],
        'checkpoint':lock['checkpoint'],'rows':len(rows),'development_replay_rows':16,
        'optimizer_updates':0,'scopes':scored})


if __name__ == '__main__':
    main()
