"""Test-only stand-in for CuPy on a CPU machine: tstep_biem imports cupy at module
level and uses cp.ndarray / cp.asarray only on its GPU path."""
import numpy as _np
ndarray = type("ndarray", (), {})
asarray = _np.asarray
