#!/usr/bin/env python3
"""Create dependencies, download XSum weights, and execute the Stage-0 audit."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--predicted-pack", type=Path, required=True)
    parser.add_argument("--pbd038-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    xsum = args.project_root / "artifacts" / "xsum"
    if not (xsum / "manifest.json").is_file():
        subprocess.run(
            [sys.executable, str(args.project_root / "scripts" / "download_xsum.py"), "--output-dir", str(xsum)],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(args.project_root / "scripts" / "audit_assets.py"),
            "--source-dir",
            str(args.source_dir),
            "--predicted-pack",
            str(args.predicted_pack),
            "--pbd038-checkpoint",
            str(args.pbd038_checkpoint),
            "--xsum-dir",
            str(xsum),
            "--output-dir",
            str(args.output_dir),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()

