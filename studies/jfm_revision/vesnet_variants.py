"""VesNet variants for the JFM revision studies (Study 2, DESIGN.md section 3).

``NoNearFieldMLARM`` is VesNet at N = 32 (``MLARM_manyfree_py``) with the near-field
correction switched off, the analogue of the middle row of Fig. 9 of the paper. Every
other part of the time step is unchanged.

What changes
------------
In ``MLARM_manyfree_py.time_step`` the velocity that each vesicle induces on the
others comes from ``computeStokesInteractions``. The original evaluates the
single-layer potential of the other vesicles by the trapezoidal rule on the sources
upsampled to Nup = ceil(sqrt(N)) N points (192 for N = 32), with the force
``trac_jump + repForce`` upsampled spectrally, and then

1. masks, for each target point, the whole contribution of every other vesicle that
   has an upsampled point within h = len0/N of it (``allExactStokesSLTarget_compare1``),
2. replaces the masked contributions by the RBF interpolant of the near-field
   velocity that the near-field networks predict on layers around the source
   vesicle (``nearFieldCorrectionUP_SOLVE``).

The variant keeps the quadrature and drops steps 1 and 2: it returns the plain
upsampled quadrature for all pairs, with the same densities, kernel and 1/(4 pi) as
the original (it calls the wrapper's own ``allExactStokesSLTarget_compare2`` with an
empty near-zone list). For a pair with no point within h of the other vesicle the
original masks nothing and the two agree to round-off; closer, the variant carries
the error of the trapezoidal rule at near-singular targets.

The near-field networks and the RBF factorisation are still evaluated by
``time_step`` (their results are not used by the variant), so the cost per step is
that of VesNet. The variant supports ``use_repulsion=False`` only (as all studies):
it returns zero for the self-induced repulsion velocity, which is what the original
computes when the repulsion force is zero.

For scale (measured once, two side-by-side template vesicles, bending-force density):
at target points within h of the other vesicle the plain quadrature differs from a
converged 4096-point sum by about 1e-5 at a gap of 0.01 and 3e-3 at a gap of 0.004,
relative to the largest velocity; so the variant departs from an exact interaction
mainly below gaps of about 0.005 = 0.04 R.
"""

from __future__ import annotations

from math import ceil, sqrt

import common

common.setup_paths()

import torch  # noqa: E402
import wrapper_MLARM_batch_compile_N32 as w32  # noqa: E402


def target_parts(nv: int) -> list[tuple[int, int]]:
    """Target-vesicle slices of the quadrature, as the original splits them
    (one part up to 504 vesicles, four up to 1048, ten beyond) to bound memory."""
    n_parts = 1 if nv <= 504 else (4 if nv <= 1048 else 10)
    bounds = [i * nv // n_parts for i in range(n_parts)] + [nv]
    return [(bounds[i], bounds[i + 1]) for i in range(n_parts)]


def upsampled_sl_velocity(src_X, src_sa, f_up, tar_X):
    """Velocity at the points ``tar_X`` (2N, nv) of each vesicle induced by the
    single-layer densities ``f_up`` (2Nup, nv) on all *other* vesicles, whose upsampled
    points and Jacobians are ``src_X`` (2Nup, nv) and ``src_sa`` (Nup, nv).

    Plain trapezoidal rule, u(x) = 1/(4 pi) sum_k sum_j [-log|r| I + r r^T/|r|^2]
    f_j sa_j 2 pi/Nup with r = x - y_j, for all source vesicles k other than the
    target's, without near-zone treatment.
    """
    nv = tar_X.shape[1]
    empty = torch.zeros(0, dtype=torch.long, device=tar_X.device)
    parts = [w32.allExactStokesSLTarget_compare2(src_X, src_sa, f_up, tar_X[:, a:b],
                                                 empty, empty, empty, offset=a)
             for a, b in target_parts(nv)]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)


class NoNearFieldMLARM(w32.MLARM_manyfree_py):
    """VesNet with the near-field correction of the vesicle-vesicle velocity switched off."""

    def computeStokesInteractions(self, vesicle, vesicleUp, info_rbf, info_stokes, L,
                                  trac_jump, repForce, velx_real, vely_real, velx_imag,
                                  vely_imag, xlayers, ylayers, standardizationValues,
                                  nlayers, first: bool, upsample=True):
        """Same signature and return layout as the original
        ``(far_field, self_repulsion_velocity, info_rbf, info_stokes)``.

        ``time_step`` adds the second value to the first and passes the last two back
        on its second call; the variant needs neither, so it returns ``None`` for them
        and ignores what it receives. The near-field arguments are unused.
        """
        if self.use_repulsion:
            raise NotImplementedError(
                "NoNearFieldMLARM supports use_repulsion=False only (as all JFM studies)")
        N = vesicle.N
        Nup = ceil(sqrt(N)) * N
        if vesicleUp.N != Nup:
            raise ValueError(f"vesicleUp has {vesicleUp.N} points, expected {Nup}")
        total_force_up = w32.upsample_fft(trac_jump + repForce, Nup)
        far_field = upsampled_sl_velocity(vesicleUp.X, vesicleUp.sa, total_force_up, vesicle.X)
        return far_field, torch.zeros_like(far_field), None, None
