"""Training-only lexical vocabulary and scorer-only fixed baseline reference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from brainncm.strict_content_words import strict_content_tokens
from brainncm.wandb_validation_contract import panel_metrics

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    assets=Path('/data/engs-pnpl/glandau/elf-cache/pbd001_simple_sentence_meg2sem_20261018')
    out=ROOT/'artifacts/content_word_auxiliary_v1'
    if out.exists(): raise FileExistsError('preserve existing derived audit')
    train=np.load(assets/'train_indices.npy'); validation=np.load(assets/'validation_indices.npy')
    assert len(train)==11315 and len(validation)==400 and not set(train)&set(validation)
    with np.load(assets/'metadata.npz',allow_pickle=True) as metadata:
        sentences=np.asarray(metadata['sentence']).astype(str)[train].tolist()
    counts=Counter(word for text in sentences for word in set(strict_content_tokens(text)))
    words=sorted(word for word,count in counts.items() if count>=2)
    assert len(words)>1
    vocab={'status':'PASSED','training_rows':11315,'minimum_document_frequency':2,
           'words':words,'train_indices_sha256':sha(assets/'train_indices.npy'),
           'metadata_sha256':sha(assets/'metadata.npz'),
           'strict_metric_sha256':sha(ROOT/'brainncm/strict_content_words.py'),
           'validation_used_for_vocabulary':False,'test_opened':False}
    source=ROOT/'artifacts/NCM-069/held_full_400_epoch_044.json'
    assert sha(source)=='1c002b55f8dcba9d2e759fcaaaf40c22d59b427a275c5db6c58f59fff70c68c2'
    baseline={'source':str(source),'source_sha256':sha(source),'epoch':44,
              'panel':'development-exposed validation400','metrics':panel_metrics(json.loads(source.read_text()),'validation400',expected_rows=400)}
    out.mkdir()
    for name,value in [('vocabulary.json',vocab),('direct_epoch44_reference.json',baseline)]:
        (out/name).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    receipt={'status':'PASSED','no_training_or_generation':True,'test_opened':False,
             'files':{name:sha(out/name) for name in ['vocabulary.json','direct_epoch44_reference.json']}}
    (out/'READY.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'vocabulary_size':len(words),'ready':receipt,'baseline':baseline},indent=2))

if __name__=='__main__':main()
