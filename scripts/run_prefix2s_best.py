#!/usr/bin/env python3
"""Run the clean-direct recipe on the registered +2 s causal-prefix asset."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def build_source() -> str:
    from run_clean_direct import build_source as clean_source

    source = clean_source()

    def replace(old: str, new: str) -> None:
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("prefix2s kernel site changed: " + old[:100])
        source = source.replace(old, new)

    replace("from validate_clean_direct import validate", "from validate_prefix2s_best import validate")
    replace(
        '"1-direct-smoke", "2a-direct-capacity4",\n'
        '        "2b-direct-capacity32", "3-direct-fixed60k",',
        '"1-prefix2s-smoke", "2a-prefix2s-capacity4",\n'
        '        "2b-prefix2s-capacity32", "3-prefix2s-fixed60k",',
    )
    replace(
        'if stage in {"1-direct-smoke", "2a-direct-capacity4"}:',
        'if stage in {"1-prefix2s-smoke", "2a-prefix2s-capacity4"}:',
    )
    replace('elif stage == "2b-direct-capacity32":', 'elif stage == "2b-prefix2s-capacity32":')
    replace(
        'held_indices = np.asarray(np.load(a.assets_dir / "validation_indices.npy"), dtype=np.int64)',
        'held_indices = np.asarray(np.load(a.stage0_dir / "validation_indices.npy"), dtype=np.int64)',
    )
    replace('if stage=="1-direct-smoke":', 'if stage=="1-prefix2s-smoke":')
    compile(source, str(ROOT / "scripts/train_content_word_auxiliary.py"), "exec")
    return source


def main() -> None:
    source = build_source()
    namespace = {"__name__": "prefix2s_best_runtime", "__file__": str(Path(__file__).resolve())}
    exec(compile(source, str(ROOT / "scripts/train_content_word_auxiliary.py"), "exec"), namespace)
    sys.argv[0] = str(Path(__file__).resolve())
    namespace["main"]()


if __name__ == "__main__":
    main()
