# Post-processing of a Ves2Dpy run

Give it the vesicle shapes of one run, and the tension if you saved it. It needs numpy, scipy and
matplotlib, and nothing else from Ves2Dpy: put this folder anywhere, for example in the root of the
clone.

```bash
# any run
python postprocess/postprocess.py output/run.bin

# two vesicles in shear flow, u = speed y
python postprocess/postprocess.py output/run.bin --tension output/run_tension.bin \
    --flow shear --speed 2000

# a cloud in parabolic flow, u = speed (1 - (y/W)^2)
python postprocess/postprocess.py output/run.bin --tension output/run_tension.bin \
    --flow parabolic --speed 2366 --half-width 5
```

`--speed` is the one of `config.json`. `--half-width` is the W the run used: `driver_vesnet.py` sets it
in `set_bg_flow` (`width`). The results go to `<run>_post/` or to `--out DIR`.

## What it computes

| Needs | Results |
|---|---|
| shapes | centers, inclination, deformation, area and length errors, smallest gap, crossed membranes |
| + `--flow` | capillary number, tilt to the local flow |
| + tension | stresslet of every vesicle; with `--flow`, the shear stress and the normal stress difference they add to the suspension |
| two vesicles in shear | lateral displacement, its limit after the collision, smallest gap |
| cloud in parabolic flow | migration, spreading, area fraction φ(y, t), lateral diffusivity against strain; with the tension, the migration that the stresslets induce |

`summary.json` has the numbers, `series.npz` every curve (arrays are snapshot × vesicle), and the PNG
files the figures. The definitions are at the top of each module.

## Saving the tension

The drivers compute the tension but do not save it. These lines write it beside the shapes.

`torch_version/driver_vesnet.py`, before the time loop and at the end of its body:

```python
    tension_name = output_dir / f"{outfile}_tension.bin"
    with open(tension_name, "wb") as fid:
        np.array([n, nv], dtype=np.float64).tofile(fid)
```

```python
        output = np.concatenate(([currtime], ten.detach().cpu().numpy().T.flatten()))
        with open(tension_name, "ab") as fid:
            output.astype(np.float64).tofile(fid)
```

`torch_version/driver_BIEM.py`, at the same places:

```python
tensionName = fileName.replace('.bin', '_tension.bin')
with open(tensionName, 'wb') as fid:
    np.array([prams['N'], prams['nv']]).astype('float64').tofile(fid)
```

```python
    output = np.concatenate(([time_], sigma.cpu().numpy().T.flatten())).astype('float64')
    with open(tensionName, 'ab') as fid:
        output.tofile(fid)
```

## Notes

- The stresslets assume no viscosity contrast, no walls and no repulsion. `--kappa` is the bending
  modulus (1 in the VesNet driver).
- Steps are thinned for large runs (`--stride K` sets it by hand): every step for a collision, every
  0.25 W/speed for a cloud, at most 400 snapshots otherwise.
- The limit of the displacement needs a collision that runs to a separation of 20 R or more, better
  40 R, with R the radius of the circle with the area of a vesicle.
- The diffusivity needs a cloud of a few hundred vesicles and more than 9 W/speed of time. φ(y, t) and
  the local spreading need a cloud that starts from a lattice.

| File | Content |
|---|---|
| `postprocess.py` | the command |
| `read_run.py` | reads the `.bin` files |
| `shapes.py` | moments, gaps, crossed membranes |
| `stresslet.py` | stresslets from shapes and tension, and what they induce |
| `collision.py`, `cloud.py` | the two cases above |
| `plots.py` | figures |
