"""Train-only ridge readouts of audio envelopes from frozen 66k ShortSpan prefixes."""
import gzip
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
import torch

import audit_sh8_shortspan_audio_bound_20261215 as audit
import evaluate_t5_held_recordings_20261215 as prior
from brainmosaic_sherlock_chunks import LazySignals
from probe_varsity_envelope_20261213 import T5_ROUTES, envelope, evaluate, new_routes

ROOT=Path.cwd()
OUT=audit.OUT/'readout_v2'
MAS_AUDIT=audit.MAS/'artifacts/MAS-296/chapter_mapping_audit.json.gz'
TRAIN_ROWS=2048
GROUP=audit.GROUP


def load_json_lines(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(line) for line in stream]


def group_maps(rows, chapter):
    out={}
    for group in {row['group'] for row in rows}:
        m=chapter['chapter_audits'][group]
        prior.require(m['status']=='PASSED_ALL_NATIVE_CHAPTER_ANCHORS', 'Unresolved training recording')
        pin=chapter['native_source_pins'][group]
        prior.require(m['native_sha256']==pin['sha256'], 'Training chapter/event pin differs')
        out[group]=(audit.event_rows(Path(pin['path']),pin['sha256']),m['mappings'],
                    {h['path']:h for h in chapter['prefix_header_inventory'][group]},pin)
    return out


def read_target(interval, headers, known):
    path=Path(interval['path'])
    prior.require(path.resolve(strict=True).is_relative_to((ROOT.parent/'LibriBrain_stimuli').resolve()),
                  'Audio source outside the pinned reference tree')
    raw=path.read_bytes()
    header=headers.riff_header(io.BytesIO(raw),len(raw))
    prior.require(header['header_sha256']==interval['header_sha256'], 'Audio header changed')
    digest=audit.sha(raw)
    if str(path) in known:
        prior.require(digest==known[str(path)]['sha256'], 'Previously audited audio bytes changed')
    rate,pcm=wavfile.read(io.BytesIO(raw))
    prior.require(rate==interval['sample_rate'] and len(pcm)==interval['frames'], 'Decoded WAV extent changed')
    return envelope(pcm[interval['start_frame']:interval['end_frame']]),digest


def inputs(spec_path, rows, intervals_by_index, indices, encoder, bridge, headers, known, label):
    reader=LazySignals(spec_path,max_cache_gb=0)
    features={name:[] for name in T5_ROUTES}
    targets=[]; nuisance=[]; groups=[]; starts=[]; hashes={}
    try:
        with torch.inference_mode():
            for start in range(0,len(indices),8):
                batch=indices[start:start+8]
                lengths=[]
                for i in batch:
                    r=rows[i]
                    bound=reader.rows[i]
                    prior.require(all(r[k]==bound[k] for k in ('group','h5','start_sample','end_sample')),
                                  'MEG and audio row coordinates differ')
                    interval=intervals_by_index[i]
                    prior.require(r['span_id']==interval['span_id'], 'MEG and audio span IDs differ')
                    target,digest=read_target(interval,headers,known)
                    previous=hashes.setdefault(interval['path'],digest)
                    prior.require(previous==digest,'Audio WAV changed during readout')
                    length=r['end_sample']-r['start_sample']
                    lengths.append(length);targets.append(target)
                    nuisance.append((length/250,len(r['exact_text'].split())))
                    groups.append(r['group']); starts.append(r['start_sample'])
                signal=torch.as_tensor(np.stack([reader[i] for i in batch]),dtype=torch.float32)
                packed=encoder(signal,subjects=torch.zeros(len(batch),dtype=torch.long),
                               functional=False,segments_length=lengths)
                prefix,mask=bridge(packed)
                prior.require(tuple(prefix.shape[1:])==(512,384) and bool((~mask).sum(1).eq(36).all()),
                              'Generator prefix layout changed')
                for name,(lo,hi) in T5_ROUTES.items():
                    features[name].append(prefix[:,lo:hi].flatten(1).numpy())
                if start%256==0:print(label,start+len(batch),len(indices),flush=True)
    finally:
        for h in reader.files.values():h.close()
    array=({k:np.concatenate(v) for k,v in features.items()},np.asarray(targets),
           np.asarray(nuisance),np.asarray(groups),np.asarray(starts),None)
    return array,hashes


def main():
    registration=Path(sys.argv[1])
    lock=prior.read(registration,sys.argv[2])
    prior.require(os.environ.get('SLURM_JOB_ID') and not torch.cuda.is_available(),'Expected CPU job')
    prior.require(prior.sha(Path(__file__))==lock['worker_sha256'],'Readout worker changed')
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    binding=prior.read(audit.OUT/'audio_binding.json',lock['audio_binding_sha256'])
    prior.require(binding['status']=='PASSED_ALL_NATIVE_CHAPTER_ANCHORS' and binding['rows']==1220
                  and binding['aligned_rows']==1219,
                  'Incomplete held audio alignment')
    held_intervals=prior.read(audit.OUT/'private_audio_intervals.json',binding['intervals_sha256'])
    panel=prior.read(audit.PANEL/'preparation_receipt.json',lock['preparation_receipt_sha256'])
    for filename,digest in panel['file_sha256'].items():
        prior.require(prior.sha(audit.PANEL/filename)==digest,'Prepared holdout changed')
    manifest,checkpoint,_=prior.bind(lock['checkpoint'])
    asset=Path(manifest['data_root'])
    ready=prior.read(asset/'READY.json',manifest['asset_ready_sha256'])
    train_spans=asset/'train/source_spans.jsonl.gz'
    prior.require(prior.sha(train_spans)==ready['files']['train/source_spans.jsonl.gz'],
                  'Training ShortSpan metadata changed')
    prior.require(prior.sha(asset/'train/signals.json')==ready['files']['train/signals.json'],
                  'Training crops changed')
    train_rows=load_json_lines(train_spans)
    prior.require(len(train_rows)==66842,'Wrong training population')
    held_rows=load_json_lines(audit.PANEL/'shortspans.jsonl.gz')
    full_idx=[i for i,r in enumerate(held_rows) if r['group']==GROUP]
    lookup={full_idx[r['index_within_recording']]:r for r in held_intervals}
    held_idx=sorted(lookup)
    prior.require(len(held_idx)==1219,'Verified held audio rows changed')
    from prepare_principled_assets import controls
    donor=controls([held_rows[i] for i in held_idx])['duration_matched']

    prior.require(prior.sha(MAS_AUDIT)==lock['training_chapter_mapping_sha256'],'Training mapping changed')
    with gzip.open(MAS_AUDIT,'rt') as stream:
        chapter=json.load(stream)
    order=np.random.default_rng(51929).permutation(len(train_rows)).tolist()
    probe_order=order[:4096]
    maps=group_maps([train_rows[i] for i in probe_order],chapter)
    train_intervals={}
    excluded_candidates=0
    for i in probe_order:
        row=train_rows[i]
        events, mapped, headers, pin=maps[row['group']]
        prior.require(pin['sha256']==row['source_event_sha256'] and pin['path']==row['source_event_path'],
                      'Training row refers to a different source event file')
        try:
            evidence=mapped[str(audit.mapping.sentence_id(row['parent_sentence_id']))]
            header=headers[evidence['candidate_wav']]
            train_intervals[i]=audit.native_interval(row,events,evidence,header)
        except (ValueError,KeyError):
            excluded_candidates+=1
            continue
        if len(train_intervals)==TRAIN_ROWS:break
    prior.require(len(train_intervals)==TRAIN_ROWS,'Training sample lacks enough auditable audio spans')
    train_ids=sorted(train_intervals)
    prior.require(GROUP not in maps and len({train_rows[i]['group'] for i in train_ids})>=3,
                  'Training acoustic readout membership changed')

    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    prior.configure()
    encoder,bridge=new_routes(lock['checkpoint']['seed'],T5_ROUTES)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=False)['models']
    prior.require(prior.model_hash(weights)==lock['checkpoint']['model_state_sha256'],'Model tensors differ')
    encoder.load_state_dict(weights['encoder'],strict=True)
    bridge.load_state_dict(weights['bridge'],strict=True)
    del weights
    headers=audit.load_header_worker()
    train,train_wavs=inputs(asset/'train/signals.json',train_rows,train_intervals,train_ids,
                            encoder,bridge,headers,chapter['observed_file_pins'],'training_audio')
    held,held_wavs=inputs(audit.PANEL/'signals.json',held_rows,lookup,held_idx,encoder,bridge,headers,{},'held_audio')
    prior.require(not (set(train_wavs.values())&set(held_wavs.values())),
                  'Byte-identical WAV crosses the training and holdout readout split')
    metrics,contrasts,_=evaluate(train,held,donor,'temporal_16')
    prior.write(OUT/'aggregate.json', {'status':'COMPLETED_SH8_FROZEN_ACOUSTIC_READOUT',
        'checkpoint':lock['checkpoint'],'held_recording':GROUP,'rows':len(held_idx),
        'candidate_held_rows':len(full_idx),'held_audio_unmapped_reasons':binding['unmapped_reasons'],
        'training_rows':len(train_ids),'training_recordings':len(set(train[3])),
        'training_candidates_without_verified_audio':excluded_candidates,'metrics':metrics,
        'primary_target_contrasts':contrasts['slow_envelope'],
        'envelope_change_contrasts':contrasts['envelope_change'],
        'speech_interval_boundary_informed':True,'physical_playback_alignment_verified':False,
        'protocol_sha256':sys.argv[2],'job_id':os.environ['SLURM_JOB_ID'],'optimizer_updates':0})


if __name__=='__main__':
    main()
