# vesnet2: one learned operator for all reduced areas and viscosity contrasts

Stand-alone; nothing in `torch_version/` is changed. Needs PyTorch only.

## Idea

For one vesicle, the membrane velocity is linear in the incident velocity v. Without
viscosity contrast, u = M1 v, and M1 depends on the shape only. The networks learn M1.
Everything else follows by algebra (`operators.py`, checked by `check.py`):

| quantity | how |
|---|---|
| viscosity contrast nu | `M_nu = (I - (1-nu) M1 (I/2 + D))^-1 M1`, D the self double layer |
| velocity outside, with contrast | single layer of `mu`, `S mu = u - v`; no double-layer sums |
| bending, any dt and modulus | `(I - dt kappa M S Bend) X_new = X + dt M v` |
| tension | eliminated inside M1 |

So the relaxation and the two tension networks are not needed, and neither is
retraining for another nu, dt or bending modulus.

## Files

- `operators.py` geometry, S, D, M1, M_nu, density mu, dipole probes, bending step
- `shapes.py`, `make_data.py` shapes with reduced area 0.5-0.98: half random, half from
  single vesicles in shear, extension, parabolic, Taylor-Green and Couette flow
- `nets.py` three encoders, same linear, rigid-exact output: `cnn`, `fno`, `attn`
- `train.py` fresh dipole probes every batch; reduced areas 0.72-0.78 held out
- `tune.py` successive halving, ranked by the worst reduced-area band
- `fewbody.py` test on pairs and 7-vesicle clusters with viscosity contrast
- `bench_direct.py` network against a batched dense solve

## Run on Hamilton

```bash
export VESNET2_CODE=~/Ves2Dpy/vesnet2 VESNET2_PYTHON=<python with torch>
cd $VESNET2_CODE; export W=/nobackup/$USER/vesnet2
sbatch jobs/bench.slurm                              # 1. does a network pay off in 2D?
sbatch jobs/data.slurm                               # 2. 160,000 shapes
$VESNET2_PYTHON tune.py sample --sweep $W/sweep1 --count 36
sbatch --array=0-35 --export=ALL,RUNG=0 jobs/tune.slurm      # 3. 10 epochs each
$VESNET2_PYTHON tune.py promote --sweep $W/sweep1 --rung 0   # prints the next array
sbatch --array=0-11 --export=ALL,RUNG=1 jobs/tune.slurm      # 30 epochs
$VESNET2_PYTHON tune.py promote --sweep $W/sweep1 --rung 1
sbatch --array=0-3 --export=ALL,RUNG=2 jobs/tune.slurm       # 90 epochs
$VESNET2_PYTHON tune.py table --sweep $W/sweep1
$VESNET2_PYTHON fewbody.py --nets $W/sweep1/<best>/net.pt    # 4. interacting vesicles
```

## Not covered yet

- Near-singular evaluation of the single layer (VesNet's five-layer network) for new shapes.
- DLD pillars and walls in the flow library.
- Coupling to `torch_version/driver_vesnet.py`.
