# Output formats, tags and sweeps (contract between drivers, jobs and analysis)

Times `t` are physical (code units); divide by `t_flow` from `config.json` for flow times.
Arrays in `.npz` chunks are concatenated over chunks with `runio.load_chunks(run_dir, prefix)`.
Every spec returned by a sweep function has keys `study`, `tag`, `est_hours` (unmeasured
GH200 estimate, used by the job scripts to pack runs) plus its parameters.

## Studies, sweeps and tags

| Driver | `--sweep` | study (directory) | tags |
|---|---|---|---|
| `run_dense.py` | `dense` (15) | `dense` | `phi0.05_Ca1` … `phi0.4_Ca4` (`runio.fmt_tag(phi=φ₀, Ca=Ca)`) |
| `run_dense.py` | `lift` (18) | `lift` | `vesnet_y0.25_Ca1`, `biem128_y0.75_Ca4`, … (`y` = y₀/W) |
| `run_dense.py` | `smoke` | `dense_smoke` | `restart_a`, `restart_b`, `cost_M2000`, `stress_phi0.4_Ca4`, `lift_vesnet`, `lift_biem128` |
| `run_pair.py` | `templates` (3) | `templates` | `Ca1`, `Ca2`, `Ca4` |
| `run_pair.py` | `pair` (96) | `pair` | `vesnet_b0.1_Ca1`, `vesnet_nonear_b1_Ca2`, `biem32_b3_Ca4`, `biem128_b0.25_Ca1`, … (`b` = b/R) |
| `run_pair.py` | `smoke` | `pair_smoke` | `smoke_vesnet`, `smoke_vesnet_nonear`, `smoke_biem32`, `smoke_biem128`, `precision_x0`, `precision_x80`, `dx0_8R`, `dx0_12R` |

Smoke details: `restart_a` and `restart_b` are identical runs (φ₀ = 0.3, Ca = 2, 48 vesicles,
200 steps); the smoke job runs `restart_b` with `--stop-at-step 100`, then again without it
(resume), and compares the two final frames. `cost_M2000`: φ₀ = 0.3, Ca = 2, M = 2000, 50 steps.
`stress_phi0.4_Ca4`: the production initial condition of `phi0.4_Ca4`, 1000 steps. `lift_*`: y₀/W = 0.5,
Ca = 2, 200 steps (VesNet) and 50 steps (BIEM). Pair smoke: b/R = 0.5, Ca = 2; `smoke_*` stop
after 300 steps; `precision_x0`/`precision_x80` (VesNet) and `dx0_8R`/`dx0_12R` (VesNet) run
to the normal stop rule; `precision_x80` shifts both vesicles by +80 in x; `dx0_12R` starts at
Δx₀ = 12R. Pair runs read their templates from `<runs>/templates/Ca<Ca>/`.

## Dense and lift runs (`run_dense.py`)

`config.json` (at least): `study, tag, kind` (`dense`|`lift`), `solver` (`vesnet`|`biem128`),
`N, M, phi0` (target), `phi0_actual, Ca, W, R, A, L, umax, U_frame, t_flow, dt, n_steps,
frame_stride, series_stride, checkpoint_every, seed, ic` (dict: `rows, cols, cell_w, cell_h,
Lc, y_extent`, or `y0` for lift), `nlayers, rbf_upsample, git, env`.

- `frames_<k>.npz`: `t` (nf,) float64, `step` (nf,) int64, `X` (nf, 2N, M) float32.
  The initial state is frame 0 (step 0).
- `series_<k>.npz`: `t` (ns,), `step` (ns,), `cx, cy, theta, deform` (ns, M) float32 from
  `common.shape_stats`; `min_gap` (ns,) and `n_close` (ns,) from `common.min_gaps(X, 1/32)`
  (inf and 0 when nothing is closer than 1/32). Sample 0 is the initial state.
- `diag.csv`: `step, t, area_err, len_err, clamp1, clamp2, gmres_matvecs, wall_s`
  (relative errors are the max over vesicles against `area0`/`len0`; `clamp1, clamp2` from
  `common.ClampCounter`, empty for BIEM; `gmres_matvecs` empty for VesNet; `wall_s` per step).
- `summary.json`: `state, stop_reason, n_steps_done, wall_total_s, s_per_step_mean,
  s_per_step_median, max_area_err, max_len_err, clamp_steps, clamp_events_total,
  peak_gpu_mem_gb`.

## Pair and template runs (`run_pair.py`)

`config.json` (at least): `study, tag, kind` (`pair`|`template`), `solver` (`vesnet`,
`vesnet_nonear`, `biem32`, `biem128`), `N, Ca, gdot, R, t_flow` (= 1/γ̇), `dt, b, b_hat, dx0,
x_offset, max_steps, template_source, git, env`.

Vesicle A starts at (x_offset − dx0/2, +b/2), vesicle B at (x_offset + dx0/2, −b/2), so in
shear u = (γ̇y, 0) they approach. The lateral offset is `dy = cy_A − cy_B`.

- `series_<k>.npz` (every step): `t, step` (ns,), `cx, cy, theta, deform` (ns, 2),
  `gap` (ns,) = `common.min_gaps(X, rmax, upsample=16 if N == 32 else 4)` (512 points per
  curve, so the point-to-point distance overestimates a gap of 0.005 by about 2 %; inf if none),
  `clamp` (ns,) int (second ClampCounter call; 0 for BIEM).
- `frames_<k>.npz` every 0.5 flow times: `t, step, X` (nf, 2N, 2) float32.
- `diag.csv`: as for dense runs.
- `summary.json`: `state, stop_reason` (`passed`|`overlap`|`nan`|`max_steps`|`fixed_steps`),
  `dy0, dy_final, delta_hat` (= (dy_final − dy0)/(2R)), `min_gap, min_gap_hat` (/R),
  `t_min_gap_flow, contact_time_flow` (time with gap < 1/32, in flow times), `n_steps,
  s_per_step_mean, max_area_err, max_len_err, clamp_events_total, gmres_matvecs_mean,
  gmres_matvecs_max`.
- Template runs also write `template_N128.npy` and `template_N32.npy` (2N,) centred at the
  origin, and their `summary.json` has `theta_final, deform_final, steady_rel_change`.
