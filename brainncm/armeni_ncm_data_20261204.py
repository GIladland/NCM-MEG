"""Strict native-channel Armeni data utilities; no legacy loader/stat fitting.

Readiness validation precedes any model use. Session010 is never accepted by
this preparation/training interface, even if a caller supplies a role label.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):value.update(chunk)
    return value.hexdigest()


def assert_role(subject,session,role):
    if subject not in {'001','002','003'} or session=='010':
        raise ValueError('Foreign subject or closed session010')
    expected='training' if session in {f'{i:03d}' for i in range(1,9)} else 'development' if session=='009' else None
    if expected is None or role!=expected:
        raise ValueError('Recording role mismatch')


class TrainingChannelMoments:
    """Float64 streaming moments; callers pass audited non-overlapping train spans."""
    def __init__(self,channels):
        if not isinstance(channels,int) or channels<=0:raise ValueError('Native channel count required')
        self.channels=channels;self.count=0;self.mean=np.zeros(channels,np.float64)
        self.m2=np.zeros(channels,np.float64);self.groups=set()

    def update(self,values,*,subject,session,role):
        assert_role(subject,session,role)
        if role!='training':raise ValueError('Normalizer may fit training recordings only')
        values=np.asarray(values,dtype=np.float64)
        if values.ndim!=2 or values.shape[0]!=self.channels or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError('Invalid/nonfinite training normalizer chunk')
        n=values.shape[1];mean=values.mean(1);m2=((values-mean[:,None])**2).sum(1)
        delta=mean-self.mean;total=self.count+n
        self.m2+=m2+delta**2*self.count*n/total
        self.mean+=delta*n/total;self.count=total
        self.groups.add(f'sub-{subject}/ses-{session}')

    def finish(self):
        if not self.count:raise ValueError('No audited training observations')
        std=np.sqrt(self.m2/self.count)
        if not np.isfinite(std).all() or (std<=0).any():raise ValueError('Nonfinite/constant training channel')
        return {'mean':self.mean.tolist(),'std':std.tolist(),'samples_per_channel':self.count,
                'channels':self.channels,'fitting_groups':sorted(self.groups),
                'fitting_role':'training','reduction':'population_channel_moments_float64'}


def standardized_window(values,normalizer,*,padded_samples,clip=10.):
    values=np.asarray(values,dtype=np.float64)
    mean=np.asarray(normalizer['mean'],np.float64);std=np.asarray(normalizer['std'],np.float64)
    if (normalizer.get('fitting_role')!='training' or values.ndim!=2
            or mean.shape!=(values.shape[0],) or std.shape!=mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any()
            or not np.isfinite(values).all() or not 0<values.shape[1]<=padded_samples
            or not np.isfinite(clip) or clip<=0):
        raise ValueError('Invalid native window/training-only normalization/padding')
    normalized=np.clip((values-mean[:,None])/std[:,None],-clip,clip).astype(np.float32)
    result=np.zeros((len(mean),padded_samples),np.float32)
    result[:,:values.shape[1]]=normalized
    return result,values.shape[1]


def seconds_to_samples(start,end,*,sfreq,clock_origin_seconds,total_samples):
    values=[start,end,sfreq,clock_origin_seconds]
    if not all(np.isfinite(x) for x in values) or sfreq<=0 or end<=start:
        raise ValueError('Invalid verified clock interval')
    a=int(np.rint((start-clock_origin_seconds)*sfreq))
    b=int(np.rint((end-clock_origin_seconds)*sfreq))
    if not 0<=a<b<=total_samples:
        raise ValueError('Out-of-bounds annotation: never clamp or shift the labelled window')
    return a,b


def verify_ready(folder):
    folder=Path(folder);ready=json.loads((folder/'READY.json').read_text())
    if ready.get('status')!='PASSED_ARMENI_NCM_DATA_READY':raise ValueError('Armeni release not model-ready')
    for flag in ['all_fitted_ancestors_eligible','clock_alignment_verified','native_channels_verified',
                 'training_normalizer_only','repeated_stimuli_excluded','complete_row_exclusion_ledger',
                 'ADA_producer_and_row_identity_verified']:
        if ready.get('audit',{}).get(flag) is not True:raise ValueError('Missing readiness gate: '+flag)
    if ready.get('protected_opened') is not False:raise ValueError('Protected boundary not established')
    for name,digest in ready['files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or sha(folder/path)!=digest:
            raise ValueError('Dataset payload/relative path changed: '+name)
    return ready


class NativeSignals:
    def __init__(self,manifest_path,*,ready_root):
        import h5py
        self.h5py=h5py;self.handles={};self.cache=OrderedDict();self.cache_bytes=0;self.limit=0
        self.ready=verify_ready(ready_root)
        relative=str(Path(manifest_path).resolve().relative_to(Path(ready_root).resolve()))
        if self.ready['files'].get(relative)!=sha(manifest_path):
            raise ValueError('Signal manifest is outside the verified release')
        self.manifest=json.loads(Path(manifest_path).read_text());self.rows=self.manifest['rows']
        self.channels=self.manifest['native_channels'];self.sfreq=self.manifest['sfreq']
        self.padded_samples=self.manifest['padded_samples'];self.normalizer=self.manifest['normalizer']
        if len(self.manifest['channel_names'])!=self.channels or len(set(self.manifest['channel_names']))!=self.channels:
            raise ValueError('Missing/duplicate native sensor identity')
        if self.normalizer['fitting_role']!='training':raise ValueError('Foreign normalization role')
        roles={}
        for row in self.rows:
            assert_role(row['subject'],row['session'],row['role'])
            if not row.get('clock_verified') or row['sfreq']!=self.sfreq or row['channel_names']!=self.manifest['channel_names']:
                raise ValueError('Unverified/mixed annotation clock or sensor layout')
            path=Path(row['h5']).resolve();key=str(path)
            if roles.setdefault(key,row['role'])!=row['role']:raise ValueError('Canonical recording crosses roles')
            if not 0<=row['start_sample']<row['end_sample'] or row['end_sample']-row['start_sample']>self.padded_samples:
                raise ValueError('Invalid/oversized signal span')

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        index=int(index)
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        row=self.rows[index];key=row['h5']
        if key not in self.handles:
            stat=Path(key).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(row['file_bytes'],row['file_mtime_ns']):
                raise ValueError('Canonical signal file changed')
            self.handles[key]=self.h5py.File(key,'r')
        data=self.handles[key][row.get('dataset','data')]
        if data.shape[0]!=self.channels or row['end_sample']>data.shape[1] or float(data.attrs['sfreq'])!=self.sfreq:
            raise ValueError('Native channel or annotation bounds changed')
        value=np.asarray(data[:,row['start_sample']:row['end_sample']])
        result,_=standardized_window(value,self.normalizer,padded_samples=self.padded_samples,
                                      clip=self.manifest['clip_standard_deviations'])
        while self.cache and self.cache_bytes+result.nbytes>self.limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=old.nbytes
        if result.nbytes<=self.limit:
            self.cache[index]=result;self.cache_bytes+=result.nbytes
        return result

    def close(self):
        for handle in self.handles.values():handle.close()
        self.handles.clear()


class Rows:
    """Original training tuple shape with native channels and explicit clock."""
    def __init__(self,folder,indices=None):
        folder=Path(folder);self.reader=NativeSignals(folder/'signals.json',ready_root=folder.parent)
        self.indices=np.arange(len(self.reader)) if indices is None else np.asarray(indices,dtype=np.int64)
        if (self.indices<0).any() or (self.indices>=len(self.reader)).any():raise ValueError('Foreign row selection')
        with np.load(folder/'metadata.npz',allow_pickle=False) as metadata:
            self.sentences=metadata['sentence'][self.indices].astype(str).tolist()
            self.groups=metadata['group'][self.indices].astype(str).tolist()
        self.ada=np.load(folder/'embeddings_ada.npy',mmap_mode='r',allow_pickle=False)
        if self.ada.shape!=(len(self.reader),1536) or not np.isfinite(self.ada).all():
            raise ValueError('Invalid genuine ADA labels')
        self.durations=[(self.reader.rows[i]['end_sample']-self.reader.rows[i]['start_sample'])/self.reader.sfreq for i in self.indices]

    def __len__(self):return len(self.indices)

    def __getitem__(self,index):
        import torch
        original=int(self.indices[index]);row=self.reader.rows[original]
        return (torch.from_numpy(self.reader[original]),torch.from_numpy(np.asarray(self.ada[original]).copy()),
                index,row['end_sample']-row['start_sample'])
