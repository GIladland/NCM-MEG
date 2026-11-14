"""Dependency-free, exact-site transformation of the pinned PNT main function."""
import ast
from pathlib import Path

REPLACEMENTS = {
    "semantic=prediction[:,:1536];target=ada[start:stop].to(device)":
        "cosine=ce.detach()*0;cont=ce.detach()*0",
    "cosine=(1-F.cosine_similarity(semantic,F.normalize(target.float(),dim=-1))).mean()":
        "# ADA cosine target and computation removed.",
    "cont=contrastive(semantic,target,.07)":
        "# ADA contrastive target and computation removed.",
    "loss=ce_weight*ce+weight*(3*cosine+2*cont+m['strict_weight']*strict)":
        "loss=ce_weight*ce+weight*m['strict_weight']*strict",
}


def transformed_main():
    path = Path(__file__).resolve().parents[1] / 'scripts/train_principled.py'
    original = path.read_text()
    functions = [node for node in ast.parse(original).body
                 if isinstance(node, ast.FunctionDef) and node.name == 'main']
    if len(functions) != 1:
        raise ValueError('Expected one registered training function')
    source = ast.get_source_segment(original, functions[0]) + '\n'
    for before, after in REPLACEMENTS.items():
        if source.count(before) != 1:
            raise ValueError('Frozen training site changed: ' + before)
        source = source.replace(before, after)
    forbidden = {'target_ada', 'semantic', 'target', 'contrastive'}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in forbidden:
            raise ValueError('Unexpected ADA dependency: ' + node.id)
    return source
