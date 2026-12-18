"""Run the late-level loss weighting with the validated refinement experiment driver."""
from pathlib import Path
import sys

from admit_glance_sherlock_proof_20261217 import ROOT, read, sha
from brainncm.balanced16_40_training_source_20261203 import replace_once

HERE = Path(__file__).resolve()
BASE_DRIVER = HERE.with_name('run_ncm520_refinement_full40_20261218.py')
PLAN = ROOT/'experiment-plans/ncm520_refinement_late_full40_20261218.json'


def driver_source():
    source = BASE_DRIVER.read_text()
    before = 'ncm520_refinement_full40_20261218'
    assert source.count(before) == 3
    source = source.replace(before, 'ncm520_refinement_late_full40_20261218')
    for old, new in [
        ("ARM = 'refinement_coarse'", "ARM = 'refinement_late'"),
        ("NAME = 'PNT_NCM520_refinement40'", "NAME = 'PNT_NCM520_late_refinement40'"),
        ("assert multipliers == [1.5]*3 + [1.]*3 + [.75]*3",
         "assert multipliers == [1.]*6 + [1.5]*3"),
    ]:
        source = replace_once(source, old, new)
    return compile(source, str(BASE_DRIVER), 'exec')


if __name__ == '__main__':
    plan = read(PLAN)
    assert sha(HERE) == plan['worker_sha256'] and sha(BASE_DRIVER) == plan['base_refinement_driver_sha256']
    if sys.argv[1] == 'check':
        driver_source()
        print('Late-refinement execution source compiled')
    else:
        exec(driver_source(), {'__name__': '__main__', '__file__': str(HERE)})
