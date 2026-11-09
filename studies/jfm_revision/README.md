# JFM revision runs on TACC Vista: runbook

This folder holds the simulations added for the JFM revision of the VesNet paper. The
physics, parameters and grids are in [DESIGN.md](DESIGN.md); the output files and tags
are in [FORMATS.md](FORMATS.md). This page says how to run everything on Vista, in order.
All commands are run from the repository root on a Vista login node unless stated
otherwise. Nothing here changes the solver.

## 1. What is run

- **Study 1, dense cloud** (`run_dense.py --sweep dense`, 15 runs). A cloud of up to 2000
  vesicles in unbounded Poiseuille flow, as in Fig. 1, for φ₀ ∈ {0.05, …, 0.4} and Ca ∈ {1, 2, 4},
  over 25 flow times. The analysis measures the lateral drift and shear-induced diffusivity
  of vesicles in the interior of the cloud.
- **Supporting, single vesicles** (`run_dense.py --sweep lift`, 18 runs). One vesicle in the
  same flow, started at three heights, with VesNet and with BIEM (N = 128). It gives the
  dilute lateral drift and the shapes at a given local Ca.
- **Study 2, pair collisions** (`run_pair.py --sweep pair`, 96 runs, after
  `--sweep templates`, 3 runs). Two vesicles colliding in shear flow, for eight offsets b/R and
  three Ca, with four solvers (VesNet, VesNet without near-field correction, BIEM N = 32 and
  N = 128). It validates VesNet against BIEM and gives the pairwise self-diffusivity to compare
  with Study 1. The templates are the shapes of single vesicles relaxed in shear, used as the
  starting shapes of all pair runs.
- **Smoke stage** (`--sweep smoke` of both drivers, one 2-hour gh-dev job). Short versions of
  everything above plus a restart test, a cost measurement at 2000 vesicles, a stress test of
  the hardest case and two probes (float32 precision, starting distance). It checks the set-up
  and measures the costs before the production runs.

## 2. One-time set-up

### 2.1 Checkout

```bash
cd $WORK
git clone https://github.com/bioflume/Ves2Dpy.git     # skip if you have a clone
cd Ves2Dpy
git fetch origin
git checkout jfm-revision-studies
```

Keep the checkout on `$WORK` or `$HOME`, not on `$SCRATCH` (files not accessed for 10 days
may be purged there). The runs go to `$WORK/ves2d-jfm-runs` and the trained weights to
`$WORK/ves2d_cache` (1 TB, not backed up, not purged).

### 2.2 Python environment

Every job sources one file that you write, named by `VES2D_ENV_SETUP`. It must load the
modules your Python packages need and activate your environment, for example
`$HOME/ves2d_env.sh`:

```bash
# $HOME/ves2d_env.sh: sourced by every job (through VES2D_ENV_SETUP)
module purge
module load gcc cuda            # the versions your torch and CuPy were installed with
source $WORK/venvs/ves2d/bin/activate
```

The environment you used for Table 3 of the paper should do, with these packages:

| Package | Why |
|---|---|
| torch, CUDA build for aarch64 | VesNet and BIEM |
| cupy-cuda12x (matching the CUDA module) | GMRES of BIEM (`tstep_biem.py`) |
| numpy, scipy | everywhere |
| tqdm | imported by `driver_vesnet.py` |
| huggingface_hub | `setup_assets.py` only (login node) |
| matplotlib | the smoke report's figure |

If you need a new environment, build it where `uname -m` prints `aarch64` (a login node, or
an interactive session on a gh node: `idev -p gh-dev -N 1 -n 1 -t 00:30:00`):

```bash
module load gcc cuda python3
python3 -m venv $WORK/venvs/ves2d
source $WORK/venvs/ves2d/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126   # or cu128
pip install cupy-cuda12x numpy scipy tqdm huggingface_hub matplotlib
```

Then add to `~/.bashrc`:

```bash
export VES2D_ENV_SETUP=$HOME/ves2d_env.sh
export VES2D_ALLOCATION=<your TACC project>     # the -A of sbatch
```

The job scripts set the rest in `jobs/env.sh`: `VES2D_ROOT` (this checkout), `VES2D_RUNS`
(default `$WORK/ves2d-jfm-runs`), `VES2D_CACHE_DIR` (default `$WORK/ves2d_cache`),
`HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS` (default 8) and `PYTHONUNBUFFERED=1`. Export any of
them yourself to override the default.

### 2.3 Trained weights (once, on a login node)

Compute nodes may have no internet, so the jobs never download. Fetch the N = 32 weights
once:

```bash
source $VES2D_ENV_SETUP
python3 studies/jfm_revision/setup_assets.py           # into $WORK/ves2d_cache
python3 studies/jfm_revision/setup_assets.py --check   # prints the paths, exit 0 if complete
```

It uses the repository `shanzhong48/ves2d-trained` (override with `VES2D_HF_REPO` or
`--repo`; set `HF_TOKEN` if the repository is private).

### 2.4 Check the environment

```bash
python3 studies/jfm_revision/check_env.py --allow-cpu    # on the login node: all but the GPU
```

It prints and checks versions, CuPy, the repository imports, the weights and the git commit.
On a GPU node (the smoke job runs it first) it also runs a small matmul, FFT, a
`torch.compile(backend="cudagraphs")` call and a 10 × 10 CuPy GMRES solve called the way
`tstep_biem.py` calls it. "check_env: OK" is what you want; otherwise see
[Troubleshooting](#9-troubleshooting).

### 2.5 Changes to core code on this branch

Three small fixes were needed before anything could run from a clean checkout; please check
them against your local copy (you may have fixed them already):

| Commit | File | Fix |
|---|---|---|
| e1ce166 | `torch_version/biem_support.py` | removes a leftover `import pdb; pdb.set_trace()` in `naiveNearZoneInfo`, which stopped every unconfined BIEM step (under Slurm it raises `BdbQuit`) |
| edf728f | `torch_version/tstep_biem.py` | defines the module-level `matvecs` counter that `time_matvec` increments (`global matvecs`); every GMRES solve raised `NameError` |
| a522744 | `model_zoo_N32/get_network_torch_N32_compile.py`, `model_zoo_N32/Net_ves_merge_nocoords_nearFourier.py` | imports `curve_batch_compile` instead of `newtorch.curve_batch_compile` (renamed in 21a2dab), and comments out the unused `torchsummary` import, so torchsummary is no longer needed |

Everything else is new code in this folder. One more change sits in the study code, not the
core: `common.BiemStepper` takes each BIEM step in a frame centred on the vesicles. Without
it, a single BIEM N = 128 vesicle at y = 2.5 stopped at step 18 with "NaN or Inf in the
logpart" (float32 cancellation in `poten.stokesSLmatrix`); with it, it ran on with the same
area and length errors.

## 3. The smoke job

```bash
studies/jfm_revision/jobs/submit_smoke.sh --dry-run    # shows the sbatch command
studies/jfm_revision/jobs/submit_smoke.sh              # prints the job id
squeue -u $USER
tail -f $WORK/ves2d-jfm-runs/logs/ves2d-smoke_<jobid>.out
```

One gh-dev job (limit 2 h; estimated about 1 h, unmeasured) runs, in this order:
`check_env.py`; the three templates; the dense smoke runs (`restart_b` stopped at step 100 and
then resumed, `restart_a` and the two single-vesicle runs four at a time, then `cost_M2000`
alone, then `stress_phi0.4_Ca4` alone for at most 45 min); the pair smoke runs
(`smoke_vesnet` and `smoke_biem128` alone, then the other six at once);
`python3 -m analysis.smoke_report`; and `jobs/pack.sh`. Indices are looked up by tag, so the
job does not depend on the order of the sweeps. A failed step does not stop the job, except
that without a GPU the runs are skipped. The smoke runs start afresh each time
(`--force`); the templates are kept if they are already complete, because the pair runs use
them.

**What to look for.**

1. The table at the end of the job log, `steps (name, exit, expected, seconds)`: every row
   should have exit = expected (`dense_restart_b_stop100` expects 99). The last line says
   "all steps did what they should" or not.
2. `$WORK/ves2d-jfm-runs/smoke_report/smoke.md`: one line per check, PASS, FAIL, FLAG
   (a number above its threshold, asks for a look), INFO (a number to read) or MISSING (a run
   it needs is absent). The numbers that matter most: the seconds per step of `cost_M2000`
   against the paper's 1.37 s and the peak GPU memory; whether the restart test matches;
   whether the stress run finished without NaN, with small area/length errors, and how often
   the velocity cap fired; the precision and Δx₀ probes.
3. `$WORK/ves2d-jfm-runs/check_env.json`: `problems` should be empty.
4. Contention: `s_per_step_mean` in `summary.json` of `pair_smoke/smoke_vesnet` (run alone)
   against `pair_smoke/precision_x0` (six at once). Their ratio says how much packing
   several pair runs on one GPU slows each of them, which sets `--parallel` below.

**What to send back.** The job packs everything (all smoke outputs without checkpoints, the
report, `check_env.json` and all logs) into `$WORK/ves2d-jfm-smoke-<date>.tar.gz` and prints
the copy line at the end of its log, for example
`scp <user>@vista.tacc.utexas.edu:/work/.../ves2d-jfm-smoke-20261110-143000.tar.gz .`
Send the tarball to Gökberk, and wait for his reply before the production batches: the
measured costs decide whether the time limits below need changing. If the job died before
packing, pack by hand on the login node:

```bash
studies/jfm_revision/jobs/pack.sh smoke templates dense_smoke pair_smoke smoke_report check_env.json
```

## 4. Production batches

First check that the templates are complete (the smoke job makes them):

```bash
python3 studies/jfm_revision/jobs/status.py templates     # 3 run(s): 3 completed
# if not:  studies/jfm_revision/jobs/submit.sh run_pair.py templates --parallel 3
```

Then look at each plan with `--dry-run` and submit it:

```bash
J=studies/jfm_revision/jobs
$J/submit.sh run_dense.py dense --max-hours 0 --dry-run   # the plan, nothing submitted
$J/submit.sh run_dense.py dense --max-hours 0             # 15 jobs, one run each
$J/submit.sh run_dense.py lift --parallel 6               # 1 job, 6 runs at a time
$J/submit.sh run_pair.py pair --parallel 8                # 1 job, 8 runs at a time
```

`submit.sh` reads the runs and their `est_hours` from the driver's `--list`, packs them into
one-node jobs so that each job's estimate, max(sum of est_hours / P, longest run), stays at
or below `--max-hours` (default 20; 0 gives one run per job), sets each job's `-t` to twice
its estimate plus 30 min (at most 48 h), refuses to submit more than 40 jobs (the per-user
limit on gh; it counts the jobs you already have in the queue), and prints the job ids. The
17 jobs above fit in the limits (20 running and 40 submitted per user). Other options:
`--indices "0-4,7"` for a subset, `--queue gh-dev` for a quick test, `--extra-args "..."` to
pass driver options to every run (`--nlayers 3 --rbf-upsample 2`, if that is what the
paper used; see section 8), and `VES2D_SBATCH_EXTRA="--gres=gpu:1"` for extra sbatch options.

**Cost** (estimates, **unmeasured**: the drivers' timing model from Table 3 of the paper,
GH200; the smoke job measures them). 1 SU = 1 node-hour.

| Sweep | Runs | GPU-hours, drivers | GPU-hours, DESIGN.md §3 | Submission | Jobs | Estimate per job | `-t` |
|---|---|---|---|---|---|---|---|
| smoke (gh-dev) | 14 + 3 templates | 1.4 | – | `submit_smoke.sh` | 1 | about 1 h | 2:00:00 |
| templates | 3 | 0.10 | – | in the smoke job | (1) | 0.06 h | 0:38:00 |
| dense | 15 | 25.8 | about 26 | `--max-hours 0` | 15 | 0.22–4.0 h | 0:57:00–8:33:00 |
| lift | 18 | 3.1 | about 3 | `--parallel 6` | 1 | 0.51 h | 1:32:00 |
| pair | 96 | 33.8 | about 34 | `--parallel 8` | 1 | 4.2 h | 8:58:00 |

The dense runs use one node each, so they cost their GPU-hours: about 26 SU. A packed job
costs its wall time, which lies between the estimate above (if the runs sharing the GPU do
not slow each other) and the sum of their GPU-hours (if they do): 0.5–3 SU for lift and
4–34 SU for pair (the pair estimate is an upper bound: most runs stop at the passage,
well before the step bound). In total about 32–65 SU, plus at most 2 for the smoke job.
`--dry-run` always shows the current numbers.

## 5. Monitoring

```bash
squeue -u $USER -o "%.10i %.16j %.9P %.8T %.10M %.10L"      # id, name, queue, state, used, left
sacct -u $USER -S $(date -d '2 days ago' +%F) --format=JobID,JobName%16,State,Elapsed,ExitCode
python3 studies/jfm_revision/jobs/status.py                  # run states of every study
python3 studies/jfm_revision/jobs/status.py dense --all      # one study, every run
```

- Job names are `<sweep>-<k>of<n>` (`dense-3of15`); job logs are
  `$WORK/ves2d-jfm-runs/logs/<name>_<jobid>.out` and end with a table index → exit code
  (0 done, 99 checkpointed, other = failed, `-` not started). Each run also has a log
  `logs/<driver>_<sweep>_<index>_<jobid>.log` and its own `run.log` in its directory
  `$WORK/ves2d-jfm-runs/<study>/<tag>/`.
- `status.json` of a run says `running`, `checkpointed`, `completed` or `failed` (with the
  step and the reason). A run shown as `running` after its job ended was killed without a
  final checkpoint (time limit, node failure); it resumes from its last periodic checkpoint
  (every 500 steps for dense runs, 2000 for pair runs, or 15 minutes).
- In `sacct`, a job that ends with exit code 99 shows `FAILED` with `ExitCode 99:0`: some
  runs were checkpointed, not failed. Resubmit (section 6). `ExitCode 1:0` means at least one
  run failed: its `status.json` and log say why. `TIMEOUT`: resubmit.

## 6. Resuming

Resubmit the same command, or the same indices with `--indices`: completed runs are skipped
in seconds and checkpointed ones resume from their checkpoint. The indices that did not
finish are in the table at the end of the job log and in `logs/<name>_<jobid>.results.tsv`.
A dense run that failed (exception or NaN) resumes from its last checkpoint if run again; a
pair run that stopped on overlap or NaN is final (that is a result, it exits 1 again). To
start one run again from scratch:
`$J/submit.sh run_pair.py pair --indices 17 --extra-args "--force"` (deletes its directory
first).

Automatic resubmission is off by default because it is not known whether Vista lets jobs
submit jobs. With `export VES2D_RESUBMIT=1` before `submit.sh`, a job that ends with 99
resubmits its unfinished indices, at most `VES2D_RESUBMIT_MAX` times (default 3).

## 7. Packing and sending back

When a sweep is complete (`status.py` shows only `completed`, or final pair failures):

```bash
$J/pack.sh dense dense             # about 0.7 GB (frames of 2000 vesicles)
$J/pack.sh lift lift
$J/pack.sh pair pair templates
```

Each writes `$WORK/ves2d-jfm-<label>-<date>.tar.gz` with the given study directories
(without `checkpoint.pt`), all logs and the `sacct` record of your jobs of the last 7 days,
and prints its size and the `scp` line. Paths in the tarballs are relative to the runs root,
so unpacking them into one folder rebuilds it.

## 8. Questions for you (DESIGN.md §6)

1. The speed and the initial condition of the Fig. 1 run (DESIGN.md §1 assumes u_max = 2366 at
   Ca = 2 and W = 5; send the original initial condition if you still have it: `run_dense.py`
   takes it with `--ic-file`). Which `nlayers` and `rbf_upsample` did the paper use? The
   drivers use 5 and 4 (`entry_vesnet.DEFAULT_PARAMS`); the examples use 3 and 2.
2. Are `gmresTol = 1e-10` (as in `driver_BIEM.py`) and Δt = 1e-5 what you used for the BIEM
   ground truth in Figs 9 and 10?
3. Your Python environment on Vista: what your `VES2D_ENV_SETUP` file contains, and the
   torch, CuPy and CUDA versions (the smoke job records them in `check_env.json`).
4. BIEM at N = 32 near another vesicle: `poten.nearSingInt_rbf` gave errors of 31 %, 72 % and
   74 % of the largest velocity at the near-zone points of two vesicles at gaps 0.03, 0.01 and
   0.004, against a converged 4096-point quadrature (N = 128 was fine, 7e-3; the plain 6×
   upsampled quadrature at N = 32 was accurate down to a gap of about 0.005). Until you have
   looked at it, the `biem32` pair runs are treated as unreliable; is this the scheme used for
   "BIEM N = 32, corrected near field" in Figs 9–10?
5. `rbf_upsample` = 1 and 3 crash in `wrapper_MLARM_batch_compile_N32.py` (`const` is set in
   `time_step` for `<= 1` but in `nearFieldCorrectionUP_SOLVE` only for `<= 0`; 3 is not
   handled), so the drivers accept 2 and 4 only.
6. `torch_version/tools/model_hub.py` passes `local_dir_use_symlinks=False` to
   `hf_hub_download`, which recent huggingface_hub versions reject; `setup_assets.py` works
   around it.
7. Early in a BIEM lift run the relative length error grows by about 1e-5 per step (1.0e-3
   after 60 steps at y₀ = 2.5, Ca = 2), and the shape correction acts only above 1 %. Is that
   what you saw for the ground truth?

And about Vista (the TACC documentation did not say): did the job see the GPU without
`--gres` (`check_env.json`, `gpu.available`)? Does `qlimits -v` show the limits used here
(gh: 48 h, 40 submitted jobs; gh-dev: 2 h, 3 submitted)? Is `SLURM_JOB_END_TIME` set in jobs
(the job log prints "the time limit ends at ..." if it is)? Can a job run `sbatch`?

## 9. Troubleshooting

| Message | What to do |
|---|---|
| `env.sh: VES2D_ENV_SETUP is not set` | export it (section 2.2) |
| `env.sh: sourcing ... returned N` | your set-up file failed (a module that does not load?) |
| `N=32 trained assets not found under ...` | run `setup_assets.py` on a login node with the same `VES2D_CACHE_DIR` |
| `No module named 'newtorch'` | `model_zoo_N32/get_network_torch_N32_compile.py` still imports the old package name; pull the branch again or tell Gökberk |
| `No module named 'tqdm'` | `pip install tqdm` in your environment |
| `CuPy is missing` or `CuPy GMRES check failed` | install the `cupy-cuda12x` that matches the loaded CUDA module; the message in `check_env.json` says what failed |
| `no GPU visible` in a gh job | try `VES2D_SBATCH_EXTRA="--gres=gpu:1"` and tell Gökberk |
| `submit.sh: N jobs would exceed the limit` | pack more per job (`--max-hours`, `--parallel`) or submit part with `--indices` |
| a job ends at once and leaves no log | the log directory did not exist: always submit with `submit.sh` or `submit_smoke.sh` |

## 10. Files

| File | What it does |
|---|---|
| `setup_assets.py` | downloads and checks the N = 32 weights (login node) |
| `check_env.py` | checks and records the node's software and GPU (`--out FILE.json`) |
| `jobs/env.sh` | the environment of every job (sourced) |
| `jobs/run_indices.sh` | runs indices of a sweep on one node, P at a time, with wall budgets and signal forwarding |
| `jobs/batch.slurm` | one production job (gh, one node); called by `submit.sh` |
| `jobs/submit.sh` | packs a sweep into jobs and submits them |
| `jobs/smoke.slurm`, `jobs/submit_smoke.sh` | the smoke stage (gh-dev) and its submission |
| `jobs/pack.sh` | makes a tarball to send back |
| `jobs/plan_jobs.py` | reads `--list`, looks up tags, packs runs (used by the scripts above) |
| `jobs/status.py` | run states from `status.json` |
