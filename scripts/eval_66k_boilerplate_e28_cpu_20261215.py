"""Replay the verified seven-row CPU evaluation at the frozen 66k epoch 28."""

import hashlib
import json
from pathlib import Path


ROOT = Path.cwd()
SOURCE = ROOT / "scripts/eval_66k_boilerplate_cpu_20261213.py"
ORIGINAL_SHA = "f18fd0705f84a7b1fb11ddbe2106c5fde3de5694c1046247d746640e57dfde09"
CHECKPOINT_SHA = "40afbaebd4d23e67dd327f8106fb7993c13e3638bfaaf4dd798bcf4e336a9807"


def worker_source():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
        raise ValueError("Original seven-row CPU worker changed")
    source = raw.decode()
    replacements = (
        ("boilerplate_66k_e14_cpu_20261213", "boilerplate_66k_e28_cpu_20261215", 1),
        ("EPOCH = 14", "EPOCH = 28", 1),
        ("116984", "233968", 2),
    )
    for old, new, expected in replacements:
        if source.count(old) != expected:
            raise ValueError(f"Unexpected original worker binding: {old}")
        source = source.replace(old, new)
    return source


def main():
    checkpoint = ROOT / "artifacts/NCM-539/model_epoch_028.identity.json"
    identity = json.loads(checkpoint.read_text())
    if identity["checkpoint_sha256"] != CHECKPOINT_SHA:
        raise ValueError("The selected retained checkpoint changed")
    namespace = {"__name__": "frozen_boilerplate_e28_worker", "__file__": __file__}
    exec(compile(worker_source(), "<frozen-66k-e28-boilerplate>", "exec"), namespace)
    namespace["main"]()


if __name__ == "__main__":
    main()
