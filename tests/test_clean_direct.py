import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainncm.clean_direct_objective import training_step


def test_clean_direct_module_exposes_training_step():
    assert callable(training_step)


def test_clean_direct_source_has_no_ncm034_parent():
    from scripts.run_clean_direct import build_source

    source = build_source()
    assert "ncm034_epoch20" not in source
    assert "saved_parent" not in source
    compile(source, "clean_direct_runtime", "exec")
