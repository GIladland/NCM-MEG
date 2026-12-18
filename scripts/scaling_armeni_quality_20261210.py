"""Additive saved-output diagnostics for33k extension,44k and native Armeni."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'campaign-status/scaling_armeni_admission_20261210/quality'


def update(limit=3):
    from brainncm.development_quality_20261208 import panel_metrics
    from scaling_armeni_admission_20261210 import read,save,sha
    pattern=re.compile(read(ROOT/'artifacts/sherlock_shortspans_v1/release/configuration.json')['boilerplate_regex'],re.I)
    endtitle=re.compile(r'^end of (?:the )?adventure of\b',re.I)
    sources=[('NCM-529',ROOT/'artifacts/NCM-529','validation1027_native_epoch_*.json',41),
             ('NCM-531',ROOT/'artifacts/NCM-531','validation1027_native_epoch_*.json',1),
             ('ARMENI001',ROOT/'artifacts/armeni_ncm_pilot_20261210','validation_armeni_native_epoch_*.json',1)]
    OUT.mkdir(exist_ok=True);count=0
    for label,root,glob,start in sources:
        dest=OUT/label;dest.mkdir(exist_ok=True)
        for source in sorted(root.glob(glob),reverse=True):
            epoch=int(source.stem.split('_')[-1]);target=dest/f'epoch_{epoch:03d}.json'
            if epoch<start or target.exists():continue
            panel=read(source)
            if label!='ARMENI001':
                flags=read(ROOT/'campaign-status/scaling_armeni_reference_flags_20261210.json')
                manifest=ROOT/'experiment-manifests'/(label+'.json')
                if panel['rows']!=1027:raise ValueError('Foreign scaling diagnostic population')
            else:
                manifest=ROOT/'campaign-status/armeni_ncm_pilot_20261210/pilot_manifest.json'
                if panel['rows']!=312:raise ValueError('Foreign Armeni diagnostic population')
                flags=[{'row':i,'group':g,'reference':t,
                        'boilerplate':bool(pattern.search(t) or endtitle.search(t)),
                        'restored_text_match':False,'restored_exact_text':False}
                       for i,(t,g) in enumerate(zip(panel['targets'],panel['groups']))]
            if panel['manifest_sha256']!=sha(manifest) or set(panel['outputs'])!=set(read(manifest)['controls']):
                raise ValueError('Saved panel/manifest/control identity mismatch')
            result=panel_metrics(panel,flags)
            result.update(panel_sha256=sha(source),source=str(source),
                          annotation_scope='Frozen scaling restoration markers' if label!='ARMENI001'
                          else 'Native Armeni boilerplate flags; no Armeni restoration pool activated, restoration flags not applicable',
                          grammar_score=False,original_population_unchanged=True)
            save(target,result);count+=1
            if count>=limit:return count
    return count
