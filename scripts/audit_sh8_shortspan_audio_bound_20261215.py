"""Original WAV identity and annotated speech-time intervals for Sherlock8 ShortSpans."""
from collections import Counter
import csv
from fractions import Fraction
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path.cwd()
MAS=ROOT.parent/'MEG-any-signal'
sys.path.insert(0,str(MAS))
from mas import brainecho_chapter_map_v3 as mapping

GROUP='0:6:Sherlock8:1'
OUT=ROOT/'campaign-status/sh8_shortspan_acoustics_20261215_bound'
PANEL=ROOT/'artifacts/sherlock_shortspans_scaling_holdout_20261215'
EVENT_SHA='4a5759c6a27526bb50b8916d38231e9810b07164f6272f34ad9d927a5a05523e'
SPANS_SHA='d299f6cb2b75b5da12fb32355a909ffe6c8fb5aa39ce9700b4d89a415bc468b5'
WAVROOT=ROOT.parent/'LibriBrain_stimuli/sh8/ch6'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def event_rows(path,digest):
    raw=path.read_bytes()
    if sha(raw)!=digest:raise ValueError('Pinned original event TSV changed')
    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''),delimiter='\t',strict=True)
    return {i:{**row,'line':i} for i,row in enumerate(reader,2)}


def native_interval(row, events, mapped, header):
    indices=row['original_event_rows']
    words=[events[i] for i in indices]
    if any(w['kind']!='word' or w['sentenceidx']!=row['parent_sentence_id'] for w in words):
        raise ValueError('ShortSpan word or sentence identity differs')
    if ' '.join(w['segment'] for w in words)!=row['exact_text']:
        raise ValueError('ShortSpan text order differs')
    if not set(indices).issubset(mapped['source_event_lines']) or header['header_sha256']!=mapped['header_sha256']:
        raise ValueError('WAV mapping or event membership differs')
    offset=Fraction(str(mapped['clock_offset_seconds']))
    origins=[Fraction(w['timemeg'])-Fraction(w['timesentence']) for w in words]
    if max(origins)-min(origins)>Fraction(1,50):
        raise ValueError('MEG and audio word clocks disagree by more than 20 ms')
    start=Fraction(words[0]['timesentence'])+offset
    end=Fraction(words[-1]['timesentence'])+Fraction(words[-1]['duration'])+offset
    if start < -Fraction(1,50) or end > Fraction(header['frames'],header['sample_rate'])+Fraction(1,50):
        raise ValueError('Speech interval lies outside the source WAV within tolerance')
    lo=max(0,int(round(start*header['sample_rate'])))
    hi=min(header['frames'],int(round(end*header['sample_rate'])))
    if hi<=lo:
        raise ValueError('No original PCM frames in speech interval')
    return {'span_id':row['span_id'],'path':mapped['candidate_wav'],'header_sha256':header['header_sha256'],
            'sample_rate':header['sample_rate'],'frames':header['frames'],'start_frame':lo,'end_frame':hi}


def load_header_worker():
    spec=importlib.util.spec_from_file_location('mas296_source_header',
          MAS/'artifacts/brainecho_chapter_map_v3/worker.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    data=(PANEL/'shortspans.jsonl.gz').read_bytes()
    if sha(data)!=SPANS_SHA:raise ValueError('Frozen ShortSpan panel changed')
    rows=[r for r in map(json.loads,gzip.decompress(data).splitlines()) if r['group']==GROUP]
    if len(rows)!=1220 or len({r['source_event_path'] for r in rows})!=1:
        raise ValueError('Wrong held recording or row count')
    events=event_rows(Path(rows[0]['source_event_path']),EVENT_SHA)
    original=load_header_worker()
    files=[]
    for path in WAVROOT.glob('*.wav'):
        match=re.fullmatch(r'SH8-CH6-([1-9][0-9]*)\.wav',path.name)
        if not match or path.is_symlink():raise ValueError('Unexpected WAV file identity')
        size=path.stat().st_size
        with path.open('rb') as stream:
            h=original.riff_header(stream,size)
        files.append({'counter':int(match[1]),'path':str(path),'bytes':size,**h})
    if not files:raise ValueError('No original chapter WAV headers available')
    # Apply the existing mapper to this explicitly requested held recording in this process.
    mapping.CLOSED=mapping.CLOSED-{GROUP}
    audit=mapping.map_chapter(GROUP,files,events.values(),
             expected_last_counter=max(h['counter'] for h in files),native_sha256=EVENT_SHA,allowed_groups={GROUP})
    os.umask(0o077)
    OUT.mkdir(exist_ok=False)
    counts=Counter()
    intervals=[]
    by_file={h['path']:h for h in files}
    if audit['status']=='PASSED_ALL_NATIVE_CHAPTER_ANCHORS':
        for i,row in enumerate(rows):
            try:
                evidence=audit['mappings'][str(mapping.sentence_id(row['parent_sentence_id']))]
                intervals.append({'index_within_recording':i,**native_interval(
                    row,events,evidence,by_file[evidence['candidate_wav']])})
            except (ValueError,KeyError) as error:
                counts[type(error).__name__+':'+(str(error) if not isinstance(error,KeyError) else 'missing_sentence_mapping')]+=1
    raw=json.dumps(intervals,indent=2).encode()
    (OUT/'private_audio_intervals.json').write_bytes(raw)
    result={'status':audit['status'],'rows':len(rows),'aligned_rows':len(intervals),'unmapped_reasons':dict(counts),
            'chapter_files':len(files),'export_margin_seconds':audit.get('export_margin_seconds'),
            'max_abs_origin_error_seconds':audit.get('max_abs_origin_error_seconds'),
            'hypotheses':[{k:h.get(k) for k in ('margin_seconds','status','blocker_count')}
                          for h in audit['margin_hypothesis_checks']],
            'physical_alignment_independently_calibrated':False,'model_executed':False,
            'intervals_sha256':sha(raw),'mapper_sha256':sha(Path(mapping.__file__).read_bytes())}
    (OUT/'audio_binding.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
