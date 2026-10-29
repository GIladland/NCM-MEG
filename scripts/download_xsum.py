#!/usr/bin/env python3
"""Download and flatten the pinned released XSum NCM checkpoint bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    checkpoint_sha = api.model_info(
        "hazyresearch/ncm-checkpoints", revision=args.revision
    ).sha
    gpt2_sha = api.model_info("openai-community/gpt2", revision="main").sha
    records = {}
    for name in ("tokenizer.pt", "generator.pt", "config.yaml"):
        source = Path(
            hf_hub_download(
                "hazyresearch/ncm-checkpoints",
                f"xsum/{name}",
                revision=checkpoint_sha,
            )
        )
        destination = args.output_dir / name
        shutil.copy2(source, destination)
        records[name] = {
            "bytes": destination.stat().st_size,
            "sha256": digest(destination),
        }
    gpt2_dir = args.output_dir / "gpt2"
    gpt2_dir.mkdir(exist_ok=True)
    for name in (
        "config.json",
        "merges.txt",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
    ):
        source = Path(
            hf_hub_download("openai-community/gpt2", name, revision=gpt2_sha)
        )
        destination = gpt2_dir / name
        shutil.copy2(source, destination)
        records[f"gpt2/{name}"] = {
            "bytes": destination.stat().st_size,
            "sha256": digest(destination),
        }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "repository": "hazyresearch/ncm-checkpoints",
                "requested_revision": args.revision,
                "resolved_revision": checkpoint_sha,
                "gpt2_repository": "openai-community/gpt2",
                "gpt2_resolved_revision": gpt2_sha,
                "files": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

