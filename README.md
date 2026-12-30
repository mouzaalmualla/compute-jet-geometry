# compute-jet-geometry

This pipeline (get_OA_radcurv.py) measures the opening angle and radius of 
curvature of simulated bent radio jets from AREPO snapshots, generating mock 
150 MHz synchrotron projections. The jet geometry is mapped once per snapshot 
by employing a 3D PCA method over the jet-tracer particles, then the line of 
sight is swept azimuthally (a "phi sweep") around the bent-plane to measure the 
jet's appearance as it would be seen from different viewing angles.

```
configs/                  per-snapshot shell configs, one per snapshot
get_OA_radcurv.py         main analysis script
run_local.sh              runs the phi sweep (or a single phi index) locally, no SLURM needed
submit_OA_radcurv.sh      SLURM submission wrapper (phi sweep as a job array)
```

### Data

**Example snapshots are hosted on Zenodo:**

**Download:** [10.5281/zenodo.25802941](https://zenodo.org/records/25802941)

Download the four snapshots from that record and place them at:

```bash
mkdir -p data/highres-0p01-L1e43
# download snapshot_015.hdf5, snapshot_037.hdf5, snapshot_064.hdf5,
# snapshot_092.hdf5 from the Zenodo record above into that directory
```

Each snapshot has a matching config in `configs/` (see below).

## Requirements

- Python 3, with `yt`, `h5py`, `numpy`, `scipy`, `matplotlib`
- SLURM, only if you use `submit_OA_radcurv.sh` instead of `run_local.sh`

## Usage

## One snapshot, one view

`--phi-index 0` always gives phi = 0, i.e. a line of sight along the
bent-plane normal - the "true bent-plane" / face-on view of the bend. This
is the usual case when you just want one clean measurement of a snapshot
rather than a full viewing-angle sweep.

Using a config (recommended — picks up all the fine-tuned parameters, e.g. PCA radii,
radial cuts, alignment mode):

```bash
./run_local.sh configs/snap015.config 0
```

Or without a config, calling the script directly:

```bash
python get_OA_radcurv.py \
  --snap-file data/snap_015.hdf5 \
  --phi-index 0 --n-phi 1 \
  --out-file rad_curvature.csv \
  --plot-file rad_curvature.png
```

Run `python get_OA_radcurv.py --help` for the full option list (jet-axis
PCA radius, projection width, radial cuts, 2D-alignment mode, etc.) — the
defaults match what the configs below use unless overridden.

### Full phi sweep, from a config

Each snapshot's config (`configs/snap015.config` etc.) drives a full sweep
over `N_PHI` viewing angles (set `--phi-index` from `0` to `N_PHI - 1`). Use
**`run_local.sh` for a 20-sample default** — no SLURM required, it just loops over the
phi indices on whatever machine you run it on:

```bash
./run_local.sh configs/snap015.config
```

If you do want it on SLURM instead, make sure to set the partition in the config
through `SBATCH_PARTITION` (set it to a real partition on your cluster), then submit with
`submit_OA_radcurv.sh` instead:

```bash
./submit_OA_radcurv.sh configs/snap015.config
```

This line sources the config and commits an `sbatch` as as a job
array; each array task re-sources the same config and calls
`get_OA_radcurv.py` with `--phi-index` set to its array index, so one
`sbatch` submission runs the whole phi sweep for that snapshot.

A config sets, at minimum:

```bash
# SLURM
SBATCH_ARRAY="0-19"
SBATCH_CPUS_PER_TASK=4
SBATCH_MEM="16G"
SBATCH_TIME="02:00:00"
SBATCH_PARTITION="hernquist"
CONDA_ENV="HT-GAL"
PY_SCRIPT="get_OA_radcurv.py"

# snapshot
SNAP_TAG="snap015"
SNAP_FILE="data/snap_015.hdf5"
OUT_DIR="out/snap015"
PLOT_DIR="plots/snap015"

# phi sweep
N_PHI=20

# 3D PCA (jet axis)
RPCA3D_MPC=0.4
CF_POWER=0.01
USE_MINOR_AXIS_3D=False

# projection
NORTH_X=0; NORTH_Y=1; NORTH_Z=0
WIDTH_MPC=1.0
DISK_RADIUS_MPC=1.0
DISK_HEIGHT_MPC=1.0

# 2D analysis
ALIGN_MODE="pca"
RPCA_MPC=0.40
RCUT_MPC=0.30
LIMIT_RCUT=False
HALF_PEAK_FRAC=0.0
MIN_VALID_PIX=3
PCA_AXIS_DEFAULT="major"
PCA_AXIS_MINOR_INDICES=()      # array-task indices that should use the 2D minor axis instead
SWITCH_PCA_90DEG=False
DO_MANUAL_PCA=False
```

`SBATCH_ARRAY` should cover `0` to `N_PHI - 1` (`run_local.sh` ignores it and
just loops the same range in bash).

## Output

Each run writes one CSV row (`--out-file`) and, if `--plot-file` is given, a
diagnostic PNG of the projected jet with the fitted spine overlaid. Key CSV
columns:

| column | meaning |
|---|---|
| `phi_deg_azimuthal` | viewing angle swept for this run (0-180 deg) |
| `L_x,L_y,L_z` | line-of-sight unit vector used |
| `jet_axis_x,jet_axis_y,jet_axis_z` | 3D-PCA jet axis |
| `r_kpc`, `r_mpc` | fitted radius of curvature |
| `is_lower_limit` | `True` if the jet was too straight to fit a circle, so `r_*` is a conservative lower limit instead |
| `opening_angle_deg` | fitted opening angle |
| `n_centroids`, `n_centroids_opening_angle` | number of spine points used for the curvature / opening-angle fits |
