"""Test set-up for the JFM revision studies (CPU only, small sizes).

* puts the study folder and the repository's packages on sys.path;
* adds a test-only CuPy stand-in when CuPy is missing (``tstep_biem`` imports
  ``cupy`` at module level; on a CPU machine it then uses SciPy's GMRES);
* pins torch to one thread so concurrent test runs stay cheap.

Run from the repository root:  python -m pytest -q studies/jfm_revision/tests
"""

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
if importlib.util.find_spec("cupy") is None:
    sys.path.insert(0, str(HERE / "stubs"))

os.environ.setdefault("OMP_NUM_THREADS", "1")

import common  # noqa: E402

common.setup_paths()

try:
    import torch  # noqa: E402

    torch.set_num_threads(1)
except ImportError:  # pragma: no cover
    pass
