#!/usr/bin/env python3
"""Run the registered NCM-126 epoch-50 extension using a frozen trainer."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scripts/train_overnight_content20.py"
BASE_SHA256 = "d7eab4565ab20a6f5cc8ced85a20a0566ef9294cf81a6318d5ff9aa750168696"


def build_source() -> str:
    source = BASE.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != BASE_SHA256:
        raise ValueError("frozen base trainer changed")
    replacements = [
        (
            "from overnight_ncm_support import validate, prepare_context, bootstrap_margin",
            "from margin_epoch30_extension_support import validate, validate_resume_state\n"
            "from overnight_ncm_support import prepare_context, bootstrap_margin",
        ),
        (
            "if state['manifest_sha256']!=manifest_hash or state['mode']!=mode:raise ValueError('resume lineage')",
            "if not validate_resume_state(state,manifest_hash,m,mode):raise ValueError('resume lineage')",
        ),
        (
            "if segment_end not in (5,10,15,20):raise ValueError('unregistered segment')",
            "if segment_end not in (25,30,35,40,45,50):raise ValueError('unregistered extension segment')",
        ),
        (
            "if m['stage']=='full20' and segment_end<20:",
            "if m['stage']=='full20' and segment_end<50:",
        ),
        (
            "if m['stage']=='full20' and (update!=28300 or epoch!=20 or [h['epoch'] for h in history]!=list(range(1,21))):",
            "if m['stage']=='full20' and (update!=70750 or epoch!=50 or [h['epoch'] for h in history]!=list(range(1,51))):",
        ),
        ("raise AssertionError('twenty complete epochs required')",
         "raise AssertionError('fifty complete epochs required')"),
        ("HISTORICALLY_EXPOSED_OVERNIGHT_TWENTY_EPOCH_DIAGNOSTIC",
         "HISTORICALLY_EXPOSED_MARGIN_FIFTY_EPOCH_EXTENSION"),
        (
            "'complete_additional_epochs':20 if m['stage']=='full20' else None,",
            "'complete_total_epochs':50 if m['stage']=='full20' else None,'complete_extension_epochs':30 if m['stage']=='full20' else None,",
        ),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"unexpected frozen trainer structure: {old}")
        source = source.replace(old, new)
    compile(source, str(BASE), "exec")
    return source


if __name__ == "__main__":
    namespace = {"__name__": "__main__", "__file__": str(BASE)}
    exec(compile(build_source(), str(BASE), "exec"), namespace)

