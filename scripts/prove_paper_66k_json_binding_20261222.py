"""Supply the standard JSON module missing from the frozen proof verifier."""

import json

import run_paper_66k_ablation_20261222 as paper


if __name__ == '__main__':
    paper.json = json
    paper.main()
