# JFM revision studies: design and contract

This folder holds the simulations added for the JFM revision of the VesNet paper
(JFM-2026-1698). It does not change the solver: everything here imports
`torch_version/` and `model_zoo_N32/` as they are, and adds drivers, job scripts
and analysis around them.

Agreed with Gökberk on 2026-11-09 (George and Shan to confirm):

1. **Study 1 (new physics):** shear-induced dispersion of a dense vesicle cloud
   in unbounded Poiseuille flow, in the free-space geometry of Fig. 1
   (no periodicity, no walls). Because the finite cloud is sheared apart in x,
   there is no statistically steady state; the study measures early-time
   statistics in the cloud interior over 25 flow times.
2. **Study 2 (validation):** pair collisions in unbounded shear flow, VesNet
   against BIEM, which also gives the pairwise self-diffusivity to compare with
   Study 1.
3. **Supporting runs:** single vesicles in the Study 1 flow (VesNet and BIEM), to
   quantify the dilute lateral drift and the shapes at a given local Ca.
4. **Machine:** TACC Vista, GH200 nodes (one H200 GPU, 96 GB), queue `gh`.

## 1. Units and fixed parameters

Code units: membrane length L = 1, bending modulus κ = 1, viscosity η = 1.

| Quantity | Value | Source |
|---|---|---|
| Points per vesicle (VesNet) | N = 32 | trained networks |
| Time step | Δt = 1e-5 | the only trained relaxation network (`relax_predict_DIFF_..._dt1E5`) |
| Reduced area | ν = 0.65 | networks trained for 0.65 only |
| Area, radius | A = νL²/(4π) = 0.05173, R = √(A/π) = 0.1283 | definition of R in Section 5.3 of the paper |
| Near-field layers | `nlayers = 5`, `rbf_upsample = 4` | paper (five layers) and `entry_vesnet.DEFAULT_PARAMS`; **the examples use 3 and 2: to confirm with Shan** |
| Repulsion | off | as in all examples |

The template vesicle is an ellipse of reduced area 0.65 (to 1e-6, by bisection),
length 1, points equispaced in arclength (`common.template_shape`). The repo's
`Curve.ellipse` stops at 1 % in reduced area (it returns 0.658), so it is not
used for the initial shapes.

**Poiseuille flow** (Studies 1 and 3): u∞ = (u_max(1 − y²/W²) − U_frame, 0), with the
imaginary walls at y = ±W, W = 5, so Cn = R/W = 0.0257 (the paper rounds this to 0.025).
Ca = 2η u_max R³/(κW) (paper, Section 5.3), so u_max = CaκW/(2ηR³).
The flow time is t_γ̇ = W/u_max = 2ηR³/(κCa) = 0.00423/Ca, i.e. 423/Ca steps per flow
time. U_frame is a uniform velocity subtracted to keep coordinates small
(exact: Stokes flow and the vesicle interactions are invariant under uniform translation).
The local capillary number at height y is Ca_loc(y) = Ca|y|/W.

**Shear flow** (Study 2): u∞ = (γ̇y, 0), Ca = ηγ̇R³/κ, so γ̇ = 473.3 Ca; the flow time
1/γ̇ is 211/Ca steps.

**Fig. 1 check.** With Ca = 2 and W = 5, u_max = 2366 and 4000 steps cover 18.9 t_γ̇,
consistent with the caption (17.5 t_γ̇ after 4000 steps). Shan to confirm the speed and to
send the original initial condition if he still has it.

## 2. Precision limit that shapes the set-up

Positions are float32. Measured here (`tests/test_common.py::test_bending_precision_vs_offset`):
the bending force of the template computed at x̄ = 100 differs from the one at x̄ = 0 by
0.4 % (1 % at x̄ = 250, 6 % at x̄ = 500), because the stored points lose digits and the
fourth derivative amplifies the loss. Subtracting each vesicle's mean before
differentiating does not help (the digits are already lost in storage). Hence:

- the cloud length is capped at Lc ≤ 60 (fewer vesicles at low φ₀);
- the frame velocity makes the fastest and slowest layers drift symmetrically:
  U_frame = u_max(1 − y_e²/(2W²)), with y_e the largest initial |y|;
- over 25 t_γ̇ the layers then drift by at most ±(y_e²/(2W²))·25W ≈ ±46 (y_e ≈ 4.3 for the
  production clouds), so |x| ≲ 75, where the bending-force round-off is about 0.3 %, the
  same as in the Fig. 1 run.
- The BIEM code (also float32) has a sharper version of the same problem: its singular
  quadrature differences points about 1e-6 apart, and a single N = 128 vesicle at y = 2.5
  stopped at step 18 with "NaN or Inf in the logpart". `common.BiemStepper` therefore takes
  every step in a frame centred on the vesicles (flow evaluated at the true positions, in
  float64); the drivers keep the BIEM state in float64.
- `precision_probe` (smoke stage) measures the effect on a pair collision directly.

## 3. Grids

Tags are deterministic and every driver supports `--list`, `--count`, `--index`,
`--dry-run`. Costs are **unmeasured** estimates from Table 3 of the paper
(GH200: 0.30, 0.56, 1.37 s/step at 504, 1020, 2000 vesicles); the smoke job's
`dense_cost` index measures the real number.

### Study 1: `run_dense.py --sweep dense` (15 runs)

- φ₀ ∈ {0.05, 0.10, 0.20, 0.30, 0.40} × Ca ∈ {1, 2, 4}.
- Cloud: jittered rectangular lattice, vesicles upright (major axis along y, as in Fig. 1),
  centres within |y| ≤ W − 0.4, length Lc = M·A/(φ₀·H), H = 2(W − 0.4);
  M = min(2000, round(φ₀·H·60/A)) → M = 534, 1067, 2000, 2000, 2000.
  The same seed is used for all Ca at a given φ₀, so the three Ca share one initial condition.
- Horizon 25 t_γ̇ (10,563 / 5,282 / 2,641 steps for Ca = 1 / 2 / 4).
- Outputs: frames every 0.25 t_γ̇; centroid, inclination and deformation of every vesicle
  every 0.05 t_γ̇; per-step diagnostics.
- Cost ≈ 26 GPU-hours (one run per node: about 4 h for the longest).

### Supporting: `run_dense.py --sweep lift` (18 runs)

Single vesicle in the same flow, y₀/W ∈ {0.25, 0.5, 0.75} × Ca ∈ {1, 2, 4} ×
solver ∈ {VesNet N = 32, BIEM N = 128}, upright start, 25 t_γ̇. Cost ≈ 3 GPU-hours
(packed several per node).

### Study 2: `run_pair.py --sweep pair` (96 runs) and `--sweep templates` (3 runs)

- b/R ∈ {0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0} × Ca ∈ {1, 2, 4} ×
  solver ∈ {`vesnet`, `vesnet_nonear`, `biem32`, `biem128`}.
- Vesicle A starts at (−Δx₀/2, +b/2), B at (+Δx₀/2, −b/2), Δx₀ = 8R, both with the
  shape of a single vesicle relaxed in the same shear for 10 flow times (BIEM N = 128,
  `templates` sweep; downsampled spectrally for N = 32), so all solvers start from
  identical shapes.
- Stop when B has passed A by Δx₀ (x_B − x_A ≤ −Δx₀), on overlap, on NaN, or at
  16R/(γ̇b) + 20/γ̇ (capped at 300 flow times).
- `vesnet_nonear`: VesNet with the near-field correction switched off (plain upsampled
  quadrature for all pairs), the analogue of Fig. 9's middle row.
- The gap is the smallest point-to-point distance at 512 points per curve (about 2 % high
  at a gap of 0.005).
- Cost ≈ 34 GPU-hours at the step bound (an upper bound: most runs stop at the passage),
  packed 8 runs per node.
- **`biem32` is flagged:** at N = 32, `poten.nearSingInt_rbf` gave errors of 31–74 % of the
  largest velocity at the near-zone points of two vesicles at gaps 0.03–0.004, against a
  converged quadrature (N = 128: 7e-3). The VesNet comparison uses `biem128` as the reference.

### Smoke and probes: `--sweep smoke` in each driver

- `env`: GPU, versions, assets present, CuPy import.
- `dense_restart`: 48 vesicles, 200 steps, stopped and resumed at step 100, compared with
  an uninterrupted run.
- `dense_cost`: φ₀ = 0.3, M = 2000, 50 steps: seconds per step and peak GPU memory.
- `dense_stress`: φ₀ = 0.4, Ca = 4 (the hardest case), 1000 steps.
- `pair_smoke`: one pair per solver, 300 steps.
- `precision_probe`: one VesNet pair collision at x̄ = 0 and at x̄ = 80 (same relative
  configuration); the difference in the final lateral offset bounds the float32 effect.
- `dx0_probe`: one pair at Δx₀ = 8R and 12R, to check the final offset does not depend on it.

## 4. Run directory contract

Every run writes to `$VES2D_RUNS/<study>/<tag>/`:

| File | Content |
|---|---|
| `config.json` | all inputs and derived quantities, git hash, versions, device |
| `status.json` | `state` ∈ {`running`, `checkpointed`, `completed`, `failed`}, step, time, reason |
| `checkpoint.pt` | state for restart, written atomically (tmp file + `os.replace`) |
| `frames_<k>.npz` | `t` (nf,), `X` (nf, 2N, M) float32 |
| `series_<k>.npz` | per-vesicle time series (see the driver docstring) |
| `diag.csv` | per-step diagnostics (area and length errors, clamp count, wall time) |
| `summary.json` | written on completion: timings, counts, the run's headline numbers |
| `run.log` | log |

Chunks `<k>` are flushed together with each checkpoint; on restart, chunks with an index
at or above the checkpoint's next chunk are deleted, so no sample is duplicated.

Exit codes: 0 completed (or already completed: the driver skips it), 99 checkpointed
before the end (time limit or signal; run again to resume), 1 failed (NaN, overlap that
stops the run, or an exception; `status.json` says why).

Every VesNet run counts how often `rescale_outlier_vel_abs` (the cap of the interaction
velocity at 0.3h per step) fires and records it per step; it changes collision
displacements, so the analysis reports it next to every diffusivity.

## 5. Analysis

- Study 1: lateral number density n(y, t); interior selection (vesicles whose
  neighbourhood is still at the initial density, away from the cloud's x-ends);
  Kramers–Moyal drift v(y) = ⟨Δy⟩/τ and diffusivity D(y) = ⟨(Δy − vτ)²⟩/(2τ) for
  interior vesicles after a transient, reported as D/(γ̇(y)R²) against Ca_loc and φ₀,
  with the lag τ varied to show a plateau; inclination and deformation against y.
- Study 2: final offset Δy∞(b), net displacement δ(b) = (Δy∞ − b)/2, minimum gap,
  contact time; pairwise self-diffusivity D_pair = (φ/π)γ̇R² ∫₀^∞ (b/R)(δ/R)² d(b/R);
  VesNet errors against BIEM N = 128 for each observable.
- Comparison: D measured in Study 1 at (φ₀, Ca_loc) against D_pair at the same Ca.

## 6. Open points to confirm with Shan

1. Speed and initial condition of the Fig. 1 run; `nlayers` / `rbf_upsample` used in the paper.
2. Whether BIEM's `gmresTol = 1e-10` (as in `driver_BIEM.py`) and Δt = 1e-5 are what he
   used for the ground truth in Figs 9–10.
3. His Python environment on Vista (the job scripts source `VES2D_ENV_SETUP`).
4. The BIEM N = 32 near-field errors above, and whether that scheme is the one behind
   "BIEM N = 32, corrected near field" in Figs 9–10.
5. BIEM's length error grows by about 1e-5 per step early in a lift run (1.0e-3 after 60
   steps at y₀ = 2.5, Ca = 2) and is corrected only above 1 %: is that what he saw?

## 7. Set-up notes and what is not yet verified

- Three core fixes were needed before anything ran from a clean checkout (README §2.5):
  a leftover `pdb.set_trace()` in `biem_support.naiveNearZoneInfo`, the undefined
  `matvecs` counter in `tstep_biem`, and the stale `newtorch` import (plus an unused
  `torchsummary` import) in `model_zoo_N32`.
- `rbf_upsample` 1 and 3 crash in the N = 32 wrapper, so the drivers accept 2 and 4.
- Both drivers measure area0/len0 after the initial arclength redistribution (on the state
  that is actually evolved; `driver_vesnet.simulate` measures before, a 3e-5 difference).
- The scripts were tested on CPU with random network weights (the trained weights could not
  be downloaded in the sandbox) and with real BIEM steps. That checks the code paths, the
  output contract and restarts, not the physics. No GPU run has been made: the smoke job is
  the first real test, and all costs above are unmeasured until it reports.
- The last round of edits to `run_pair.py` (gap at 512 points, float64 BIEM state, area0/len0
  after redistribution) was made without re-running its tests.
- Agreed changes to the analysis, not yet implemented (it is only needed once results come
  back): lags up to 8 flow times, with the reported lag chosen per bin by the local strain
  γ̇(y)τ ≥ 2; neighbour radius scaled with φ₀ (expected count about 10, r_n = R·√(10/φ₀));
  and a check of the censoring bias of the both-ends interior mask (1–5 % low in the
  synthetic tests) against a start-only mask.
