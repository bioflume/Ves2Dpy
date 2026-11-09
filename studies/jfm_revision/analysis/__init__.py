"""Analysis of the JFM revision runs (DESIGN.md section 5, FORMATS.md).

Run from ``studies/jfm_revision``::

    python3 -m analysis.smoke_report --runs ROOT --out DIR
    python3 -m analysis.dense   --runs ROOT --out DIR     # Study 1 (and --study dense_smoke)
    python3 -m analysis.lift    --runs ROOT --out DIR     # supporting single-vesicle runs
    python3 -m analysis.pair    --runs ROOT --out DIR     # Study 2
    python3 -m analysis.compare --runs ROOT --out DIR     # Study 1 against Study 2

``ROOT`` is the runs root, the directory that holds ``dense/``, ``pair/``, ``lift/`` and so
on (``$VES2D_RUNS`` on Vista, or the folder a batch tarball was unpacked into). Each script
writes ``<name>.json`` (strict JSON: NaN as null, infinities as the strings "inf"/"-inf"),
``<name>.md`` (tables) and PNG figures into ``DIR``.

Modules: ``stats`` (estimators, independent of file formats), ``runs`` (reading run
directories, writing outputs), ``figures`` (plot style), one module per analysis, and
``synthetic`` (run directories in the FORMATS.md layout built from known models, for the
tests and for a dry run of the whole chain before real data arrive).
"""

import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
if str(STUDY_DIR) not in sys.path:  # flat imports of common.py and runio.py
    sys.path.insert(0, str(STUDY_DIR))
