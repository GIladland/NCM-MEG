"""Read-only comparison of registered parent inventory and exposed panel texts.

Run from BrainNCM. No model inference, optimization, or protected data access.
The inventory was copied unchanged from the registered NCM-020 inventory path.
"""
import collections
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parents[2]
inventory = Path(__file__).with_name('parent_rows.json')
panel = root / 'artifacts/NCM-089/input_ncm069_full400_epoch044.json'
assert hashlib.sha256(inventory.read_bytes()).hexdigest() == '180a3091c3b639a67dbf71933faecaccab79dc310f81f85df1355dbfb2e9ce4b'
assert hashlib.sha256(panel.read_bytes()).hexdigest() == '1c002b55f8dcba9d2e759fcaaaf40c22d59b427a275c5db6c58f59fff70c68c2'
rows = json.loads(inventory.read_text())
held = json.loads(panel.read_text())
train = [r for r in rows if r['split'] == 'train' and r['length_eligible']]
def text_key(text):
    return ' '.join(re.findall('[a-z]+', str(text).lower()))
texts = {text_key(r['sentence']) for r in train}
groups = {r['group'] for r in train}
hits = [i for i, text in enumerate(held['targets']) if text_key(text) in texts]
print(json.dumps({
    'parent_train_rows': len(train),
    'historical_rows': len(held['targets']),
    'parent_training_exact_text_overlap_rows': len(hits),
    'exact_overlap_by_panel_group': dict(collections.Counter(held['groups'][i] for i in hits)),
    'parent_training_recording_overlap': dict(collections.Counter(g for g in held['groups'] if g in groups)),
    'final_test_opened': False,
}, indent=2))
