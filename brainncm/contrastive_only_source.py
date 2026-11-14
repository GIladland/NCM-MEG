"""Exact-site removal of cosine supervision from the frozen PNT trainer."""
import ast
from pathlib import Path


def transformed_main():
    path = Path(__file__).resolve().parents[1] / 'scripts/train_principled.py'
    raw = path.read_text()
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'main']
    if len(nodes) != 1:
        raise ValueError('Expected one frozen training main')
    source = ast.get_source_segment(raw, nodes[0]) + '\n'
    replacements = {
        'cosine=(1-F.cosine_similarity(semantic,F.normalize(target.float(),dim=-1))).mean()':
            'cosine=ce.detach()*0',
        "loss=ce_weight*ce+weight*(3*cosine+2*cont+m['strict_weight']*strict)":
            "loss=ce_weight*ce+weight*(2*cont+m['strict_weight']*strict)",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError('Frozen cosine site changed')
        source = source.replace(before, after)
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
    if any(isinstance(n.func, ast.Attribute) and n.func.attr == 'cosine_similarity' for n in calls):
        raise ValueError('Cosine loss remains')
    if sum(isinstance(n.func, ast.Name) and n.func.id == 'contrastive' for n in calls) != 1:
        raise ValueError('Expected one retained ADA contrastive term')
    return source
