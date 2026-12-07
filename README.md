# QSO HOD Sample Generation

> **This branch (`old_LRG`) also contains an LRG pipeline** —
> `generate_lrg_hods.py` + `config/lrg_hod.yaml` — which runs AbacusHOD's
> LRG tracer over a pre-supplied parameter table following
> Ivanov et al. 2024 ([arXiv:2409.10609](https://arxiv.org/abs/2409.10609)).
> See [LRG HOD Generation](#lrg-hod-generation-this-branch) below.

Generate QSO Halo Occupation Distribution (HOD) mock catalogs across a
parameter space drawn from the priors in **Table II of
Yuan et al. 2023** ([arXiv:2306.06314](https://arxiv.org/abs/2306.06314))
using [AbacusHOD](https://abacusutils.readthedocs.io/en/latest/hod.html)
and the [AbacusSummit](https://abacussummit.readthedocs.io) N-body simulations.

The simulation data is **not** included in this repository — point the config
at wherever you have the AbacusSummit boxes stored.

---

## HOD model

QSO central occupation (Zheng+2007 form):

```
<N_cen>(M) = p_max/2 · erfc[ ln(M_cut / M) / (√2 σ) ]
```

Satellite occupation:

```
<N_sat>(M) = [(M − κ M_cut) / M1]^α   for M > κ M_cut, else 0
```

Note: the satellite occupation is **not** modulated by `<N_cen>`. QSO satellites
are treated independently of the central (unlike the LRG form in Zheng+2007).

### Varied parameters — priors from Table II of Yuan+2023 (QSO column)

| Parameter     | Prior              | Bounds        | Description                                      |
|---------------|--------------------|---------------|--------------------------------------------------|
| `logM_cut`    | N(12.7, 1.0)       | [11.2, 14.0]  | log₁₀ min halo mass [log₁₀ M☉/h]                |
| `logM1`       | N(15.0, 1.0)       | [12.0, 16.0]  | log₁₀ satellite characteristic mass              |
| `sigma`       | N(0.5,  0.5)       | [0.0,  3.0]   | width of the central occupation step             |
| `alpha`       | N(1.0,  0.5)       | [0.3,  2.0]   | satellite power-law slope                        |
| `kappa`       | N(0.5,  0.5)       | [0.3,  3.0]   | satellite truncation parameter                   |
| `alpha_c`     | N(1.5,  1.0)       | [0.0,  2.0]   | central velocity bias                            |
| `alpha_s`     | N(0.2,  1.0)       | [0.0,  2.0]   | satellite velocity bias                          |
| `log10_f_ic`  | N(−1.35, 0.5)      | [−2.1, −0.6]  | log₁₀ incompleteness / max central occupation; `p_max = 10^log10_f_ic` (called *f_ic* in Yuan+23 Fig 12) |

### Fixed parameters

All assembly-bias and satellite profile-rank parameters are set to zero.

---

## Sampling strategy

With 8 parameters, a Cartesian grid is impractical. Instead the script draws
`n_samples` points using one of two strategies (set via `param_space.sampling`
in the config):

| Strategy | Description                                                              |
|----------|--------------------------------------------------------------------------|
| `lhs`    | **Latin Hypercube Sampling**, uniform within bounds **(default)**. Gives the best parameter-space coverage for a given N; recommended for building emulator training sets. |
| `prior`  | Truncated-Gaussian draws matching the Table II priors. Useful when you want samples weighted like the prior distribution. |

---

## Setup

```bash
git clone <this-repo>
cd <repo>
pip install -r requirements.txt
```

### Edit the config

Open `config/abacus_hod.yaml` and fill in your local paths:

```yaml
sim_params:
    sim_name: 'AbacusSummit_base_c000_ph000'
    sim_dir:       '/path/to/AbacusSummit/'
    output_dir:    '/path/to/output/mocks/'
    subsample_dir: '/path/to/output/subsample/'
    z_mock: 1.1
```

Optionally adjust the number of samples, sampling method, or parameter bounds:

```yaml
param_space:
    n_samples: 1000    # total HOD runs
    sampling: 'lhs'    # 'lhs' or 'prior'
    seed: 42
```

---

## Running

### Step 1 — prepare the simulation (once per box/redshift)

Subsamples the halo catalog and computes environmental quantities.
Only needed once; subsequent runs reuse the saved data.

```bash
python generate_qso_hods.py --prepare_sim --path2config config/abacus_hod.yaml
```

### Step 2 — generate the HOD catalogs

```bash
python generate_qso_hods.py \
    --path2config config/abacus_hod.yaml \
    --output      output/qso_hods.hdf5 \
    --Nthread     32
```

Both steps can be combined by passing `--prepare_sim` together with the other flags.

### All options

```
--path2config   Path to the YAML config  (default: config/abacus_hod.yaml)
--output        Output HDF5 file         (default: output/qso_hods.hdf5)
--Nthread       Threads per HOD run      (default: 16)
--no_rsd        Disable redshift-space distortions
--prepare_sim   Run prepare_sim before generating HODs
--verbose       Print per-halo AbacusHOD output
```

---

## Helper scripts

### `compute_number_density.py` — comoving number density per run

```bash
python compute_number_density.py output/qso_hods.hdf5 --box_size 2000
```

Prints summary statistics (`n_bar` min / max / median) and optionally saves
an `.npz` file with `n_bar` and `n_gal` arrays:

```bash
python compute_number_density.py output/qso_hods.hdf5 --box_size 2000 \
    --output output/nbar.npz
```

Can also be imported as a module:

```python
from compute_number_density import compute_number_densities
result = compute_number_densities("output/qso_hods.hdf5", box_size_mpch=2000.0)
print(result["n_bar"])   # ndarray, shape (n_runs,), units (Mpc/h)^{-3}
```

### `plot_occupation.py` — occupation functions vs halo mass

```bash
python plot_occupation.py \
    --logM_cut 12.7 --logM1 14.5 --sigma 0.5 \
    --alpha 1.0 --kappa 0.5 --log10_f_ic -1.35 \
    --output occupation.png
```

Produces a log–log plot of `<N_cen>(M)`, `<N_sat>(M)`, and `<N_tot>(M)`.
Can also be used as a module (see `plot_occupation` and `n_cen` / `n_sat`
functions).

---

## Output format

Two outputs are written automatically:

| Output | Best for |
|--------|----------|
| `qso_hods.hdf5` | Random access to individual runs; preserves all metadata |
| `catalogs/NNNNNN.npy` | Fast per-run structured NumPy arrays; no h5py dependency |

### HDF5 layout

```
qso_hods.hdf5
├── attrs              n_runs, param_names, sampling, seed, want_rsd,
│                      sim_name, z_mock
├── param_space/
│   ├── logM_cut/      attrs: prior_mean, prior_sigma, bounds_lo, bounds_hi
│   ├── logM1/         attrs: …
│   └── …              (one group per varied parameter)
├── params             [n_runs × 8]  parameter vectors; columns = param_names
├── n_gal              [n_runs]      total QSO count per run
├── fixed_params/
│   └── attrs          s, s_v, s_p, s_r, Acent, Asat, Bcent, Bsat, ic
└── catalogs/
    ├── 000000/
    │   ├── attrs      logM_cut, logM1, sigma, alpha, kappa, alpha_c,
    │   │               alpha_s, log10_f_ic, n_gal
    │   ├── x          [n_gal]  comoving x     [Mpc/h]  (real-space)
    │   ├── y          [n_gal]  comoving y     [Mpc/h]  (real-space)
    │   ├── z          [n_gal]  comoving z     [Mpc/h]  (real-space)
    │   ├── z_rsd      [n_gal]  redshift-space z [Mpc/h] (only if want_rsd=True)
    │   ├── vx         [n_gal]  peculiar vx    [km/s]
    │   ├── vy         [n_gal]  peculiar vy    [km/s]
    │   ├── vz         [n_gal]  peculiar vz    [km/s]
    │   ├── mass       [n_gal]  host halo mass [M☉/h]
    │   └── id         [n_gal]  host halo id
    └── …
```

### Per-catalog `.npy` layout

One file per HOD run, written to `output/catalogs/` immediately after each run
completes.  Each file is a **1-D structured NumPy array** (one element per galaxy):

```
catalogs/000042.npy   (load with cat = np.load("catalogs/000042.npy"))
└── structured array, fields:
    x       [n_gal]   comoving x        [Mpc/h]  real-space
    y       [n_gal]   comoving y        [Mpc/h]  real-space
    z       [n_gal]   comoving z        [Mpc/h]  real-space
    z_rsd   [n_gal]   redshift-space z  [Mpc/h]  only if want_rsd=True
    vx      [n_gal]   peculiar vx       [km/s]
    vy      [n_gal]   peculiar vy       [km/s]
    vz      [n_gal]   peculiar vz       [km/s]
    mass    [n_gal]   host halo mass    [M☉/h]
    id      [n_gal]   host halo id
```

### Reading the output

**NumPy (per-run `.npy`):**

```python
import numpy as np

cat = np.load("output/catalogs/000042.npy")

x, y, z = cat["x"], cat["y"], cat["z"]
z_rsd   = cat["z_rsd"]   # redshift-space z (if want_rsd=True)
mass    = cat["mass"]
```

**HDF5:**

```python
import h5py
import numpy as np

with h5py.File("output/qso_hods.hdf5", "r") as f:
    params = f["params"][:]        # shape (n_runs, 8)
    cols   = list(f["params"].attrs["columns"])
    n_gal  = f["n_gal"][:]

    # Find the run closest to a target parameter value
    idx = np.argmin(np.abs(params[:, cols.index("logM_cut")] - 12.5))
    print(f"Run {idx}: logM_cut={params[idx, 0]:.3f}, N_QSO={n_gal[idx]}")

    cat = f[f"catalogs/{idx:06d}"]
    x, y, z = cat["x"][:], cat["y"][:], cat["z"][:]
```

---

# LRG HOD Generation (this branch)

`generate_lrg_hods.py` runs AbacusHOD's **LRG** tracer (with velocity bias,
assembly bias, and the satellite-profile parameter `s`) once per row of a
pre-supplied parameter table — no sampling happens at runtime.

The repo ships **`lrg_params_eq74.npy`** — 10500 parameter vectors drawn
(Latin Hypercube, seed 42) from the flat priors of **eq. (74) of Ivanov,
Obuljen, Cuesta-Lazaro & Toomey 2024**
([arXiv:2409.10609](https://arxiv.org/abs/2409.10609)), who generated
10500 LRG mocks at z = 0.5 on the AbacusSummit fiducial cosmology with
AbacusHOD (Yuan et al. 2022,
[arXiv:2110.11412](https://arxiv.org/abs/2110.11412)). Regenerate or
resample the table with `make_lrg_param_table.py` (`--method uniform`
gives paper-style independent uniform draws instead of LHS).

## Input parameter table

A `.npy` array of shape (N, 14). Columns, in order:

| # | Column | eq. (74) prior | Passed to AbacusHOD? |
|---|--------|----------------|----------------------|
| 0 | `logM_cut` | [12, 14] | yes |
| 1 | `logM1` | [13, 15] | yes |
| 2 | `logsigma` | [−3.5, 1.0] | no — stored for reference |
| 3 | `alpha` | [0.5, 1.5] | yes |
| 4 | `alpha_c` | [0, 1] | yes |
| 5 | `alpha_s` | [0, 2] | yes |
| 6 | `kappa` | [0, 1.5] | yes |
| 7 | `s` | [0, 1] | yes |
| 8 | `Acent` | [−1, 1] | yes |
| 9 | `Asat` | [−1, 1] | yes |
| 10 | `Bcent` | [−1, 1] | yes |
| 11 | `Bsat` | [−1, 1] | yes |
| 12 | `sigma` | = 10^logsigma | yes (used directly) |
| 13 | `nbar` | NaN — measured output, not an input | no — stored for reference |

All twelve varied parameters, including `s`, use exactly the eq. (74)
ranges.

Fixed parameters (not in the table): `s_v = s_p = s_r = 0`, `ic = 1`.

## Running on NERSC Perlmutter

### Getting the simulation data

**Nothing to download.** AbacusSummit is already staged on disk at NERSC
in a world-readable location, which `config/lrg_hod.yaml` points at by
default:

```
/global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/
```

The `/public/` component is what makes it open to every NERSC user —
`desi` in the path is merely where it is hosted and does **not** mean you
need collaboration membership. For compute-node jobs there is a faster
read-only mount of the same data at
`/dvs_ro/cfs/cdirs/desi/public/cosmosim/AbacusSummit/`.

Layout is `<sim_name>/halos/z0.500/halo_info/halo_info_000.asdf`, … Not
every simulation is staged on disk (some live only on HPSS tape), so
check yours is present first:

```bash
ls /global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/AbacusSummit_base_c000_ph000/halos/
```

> Do **not** use `/global/cfs/cdirs/desi/cosmosim/Abacus/` (no `public/`).
> That is the collaboration-only copy and fails with "Permission denied"
> unless you are in the `desi` unix group.

### One-time setup

No GitHub keys needed on Perlmutter — copy the repo over as a zip:

```bash
# On your laptop (or grab a zip that was already made for you):
git archive --format=zip --prefix=ctest1/ -o ctest1_old_LRG.zip old_LRG
scp ctest1_old_LRG.zip <user>@perlmutter.nersc.gov:~/

# On Perlmutter:
unzip ctest1_old_LRG.zip && cd ctest1

# tell the scripts where your conda lives (once):
cp slurm/env.local.sh.example slurm/env.local.sh
conda info --base                 # <- put this path in CONDA_BASE
${EDITOR:-nano} slurm/env.local.sh

bash slurm/setup_env.sh           # creates the env + installs deps
```

Run `setup_env.sh` on a **login node**, not via `sbatch`. It is idempotent
— safe to re-run if it fails partway.

`slurm/env.local.sh` is gitignored, so your paths survive re-unzipping the
repo. It works with **your own conda installation** (the default), NERSC's
conda module (`USE_CONDA_MODULE=1`), or your own activation script
(`ENV_READY=1`) — see `slurm/env.local.sh.example` for all three.

> **Why this is needed:** batch jobs inherit your `PATH` but not shell
> functions, so a bare `conda activate` fails inside a job script even
> when it works in your login shell. The scripts source
> `$CONDA_BASE/etc/profile.d/conda.sh` first to define it.

(`git clone` + `git checkout old_LRG` works too if you have keys set up.)

Edit `config/lrg_hod.yaml`: replace `<u>/<user>` in the `$PSCRATCH` paths
with your username, and confirm `sim_name` / `z_mock` match the snapshot
you want (z = 0.5 matches Ivanov+2024).

### Submit

The generation is embarrassingly parallel across table rows and runs as a
SLURM **job array** (16 shards × ~20–40 min, 1 h walltime request; short
jobs also backfill much faster in the queue than one long job):

```bash
# once per box + redshift — builds halo subsamples, wait for it to finish:
sbatch slurm/perlmutter_prepare_sim.sbatch

# then the array (finishes in well under an hour of wall-clock):
sbatch slurm/perlmutter_lrg_hods_array.sbatch
```

The scripts work whether you submit from the repo root or from `slurm/`.
From anywhere else, point them at the repo:

```bash
sbatch --export=ALL,REPO_DIR=/path/to/ctest1 slurm/perlmutter_prepare_sim.sbatch
```

Other overrides, passed the same way via `--export=ALL,...` or set once in
`slurm/env.local.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `CONDA_BASE` | auto-detected | conda root (dir containing `etc/profile.d/conda.sh`) |
| `CONDA_ENV` | `abacus` | env name, or a full prefix path |
| `USE_CONDA_MODULE` | `0` | set `1` to `module load conda` (NERSC's conda) |
| `ENV_READY` | `0` | set `1` if `env.local.sh` activates the env itself |
| `REPO_DIR` | submit dir | repo location |
| `OUTDIR` | `$PSCRATCH/lrg_hods` | where catalogs are written |

Each array task writes per-run `.npy` catalogs named by **global row
index** (no collisions) and its own small metadata-only
`lrg_hods_rowsSTART-END.hdf5` shard; the `row_index` dataset in each
shard maps entries back to table rows. To change the shard count, edit
both `--array=0-15` and `NSHARDS=16`. A serial fallback
(`slurm/perlmutter_lrg_hods.sbatch`) runs all rows in one job (~5–8 h).

### Storage warning

With the base (2 Gpc/h)³ box and the Ivanov+2024 number densities
(median n̄ ≈ 1.1×10⁻³ (Mpc/h)⁻³ → ~9M galaxies/run, up to 66M), the
per-run `.npy` catalogs for all 10500 runs total roughly **8 TB** —
a large fraction of the default 20 TB `$PSCRATCH` quota, and `$PSCRATCH`
is purged (~8 weeks). Consider computing your summary statistics inside
the loop instead of keeping every catalog, or keeping catalogs for a
subset of rows only.

## Output

All galaxy data lives in the per-run structured `.npy` catalogs
(`catalogs/NNNNNN.npy`, named by global table row) with fields
`x, y, z, z_rsd, vx, vy, vz, mass, id` (real-space positions; `z_rsd`
computed plane-parallel along z at `z_mock`). The HDF5 file is a small
**metadata-only index** (a few MB): the parameter table, `row_index`,
`n_gal`, `nbar`, `logsigma`, and the run configuration — no per-galaxy
datasets.

### Sharing results with another NERSC user

```bash
bash slurm/share_dir.sh <their_username> $PSCRATCH/lrg_hods
bash slurm/share_dir.sh <their_username> $PSCRATCH/lrg_hods --check   # diagnose only
```

Grants read access via user ACLs on the target tree **and every ancestor
directory you own** — Unix needs execute permission on every path
component, and `$PSCRATCH/<user>` is created `0700`, so a recursive
`chmod` on the data directory alone is never enough. Also sets a default
ACL (new files inherit) and repairs the ACL mask, which a `chmod` run
after `setfacl` silently clobbers. Prints exactly which component still
blocks access, if any.

Note `$PSCRATCH` is purged (~8 weeks) and not backed up — for durable
sharing use CFS (`/global/cfs/cdirs/<project>/`).

### Small-box companion run (500 Mpc/h)

A separate, cheap regeneration of the **same 10500 HODs** on an
AbacusSummit `small` box — same particle mass as the base box, 64× less
volume, so catalog `NNNNNN` corresponds row-for-row to the base run.
Output goes to its own directory (`$PSCRATCH/lrg_hods_small/`) and never
touches the base-box catalogs.

Small boxes sit under a **`small/` subdirectory** of the AbacusSummit tree
(`<root>/small/<sim>/halos/z0.500/`, cleaning under
`<root>/cleaning/small/<sim>/z0.500/`), so `sim_dir` points at
`<root>/small/`. Check the phase is staged on disk first:

```bash
sed -i "s|/pscratch/sd/<u>/<user>|$PSCRATCH|g" config/lrg_hod_small.yaml
ls /global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/ | head           # which phases exist?
ls /global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/AbacusSummit_small_c000_ph3000/halos/

sbatch slurm/perlmutter_prepare_sim_small.sbatch       # once; minutes
sbatch slurm/perlmutter_lrg_hods_small_array.sbatch    # 4 tasks, ~5–15 min each
```

If the phase is **not** on disk, fetch just its z = 0.5 products (a few GB)
from the public AbacusSummit Globus collection into your scratch:

```bash
pip install globus-cli && globus login                # once
bash slurm/globus_fetch_small.sh --list               # phases available on the collection
bash slurm/globus_fetch_small.sh                      # transfer ph3000 (SIM=... for another)
# then in config/lrg_hod_small.yaml:  sim_dir: '$PSCRATCH/AbacusSummit/small/'
```

The script transfers only what `prepare_sim` reads — `halo_info`,
`halo_rv_A`, `field_rv_A` and the `cleaning/` tree — mirroring the official
layout so abacusutils' cleaned-catalog auto-detection works unchanged.

Expect ~64× fewer galaxies per catalog (median ~1.4×10⁵, ~130 GB total)
and possibly empty catalogs at high `logM_cut` — a 500 Mpc/h box has few
>10¹⁵ M☉/h halos. The HDF5 shards record the box side in the `box_size`
attribute so readers don't hardcode 2000 vs 500 (see `READING_OUTPUT.md`).

To run another phase, copy the config, change `sim_name`, and pass
`CONFIG=`/`OUTDIR=` overrides — phases ph3000–ph4999 are irregularly
numbered, so check the directory exists first:

```bash
sbatch --export=ALL,CONFIG=config/lrg_hod_small_ph3001.yaml \
       slurm/perlmutter_prepare_sim_small.sbatch
sbatch --export=ALL,CONFIG=config/lrg_hod_small_ph3001.yaml,OUTDIR=$PSCRATCH/lrg_hods_small_ph3001 \
       slurm/perlmutter_lrg_hods_small_array.sbatch
```

**Rerun with the fixed abacusutils** (see "All 25 base phases" below for the
bug): one job does prepare_sim and all 10500 rows, into new folders
(`$PSCRATCH/lrg_hods_envfix/subsamples/`, `$PSCRATCH/lrg_hods_small_envfix/`).
Resubmitting it continues where it stopped.

```bash
ls /global/cfs/cdirs/desi/public/cosmosim/AbacusSummit/small/AbacusSummit_small_c000_ph3000/halos/z0.500/halo_info/*.asdf | wc -l
sbatch slurm/perlmutter_small_envfix.sbatch
```

The first line says whether the rerun is needed: with a single file the earlier
code already saw every neighbour, and the earlier small-box catalogs have no
slab pattern.
`AbacusSummit_small_c000_ph3000` has a single file, so its catalogs do not
need this rerun.

Matching a mesh across boxes means keeping the **cell size**, not N:
N_small = N_base / 4 (576³ ↔ 144³, 1152³ ↔ 288³, 1024³ ↔ 256³).

### All 25 base phases for one HOD row (ph000–ph024)

The same pipeline as for `AbacusSummit_base_c000_ph000`, repeated on every c000
phase box for one table row (default **1003**) at Nmesh 512: the HOD catalog,
then your `my_generate_shifted_fields.py` and `lrgs.py`.

**Use abacusutils from GitHub main.** Every release up to v2.1.2 computes the
assembly-bias environment one halo file at a time, so catalogs with Bcent or
Bsat ≠ 0 carry a pattern of period L/34 along x (spikes at k = 34 n · 2π/L).
[PR #207](https://github.com/abacusorg/abacusutils/pull/207) fixes it on main.
The phase jobs refuse to run without the fix and write to new folders, so the
earlier catalogs are neither read nor overwritten.

```bash
bash slurm/setup_env_envfix.sh                   # 0. once: conda env abacus_envfix, abacusutils from GitHub main
bash slurm/check_phases.sh                       # 1. status: halos, cleaning, subs, IC, cat, fields, lrgs
sbatch slurm/perlmutter_phases_hod_array.sbatch  # 2. prepare_sim + row 1003, one array task per phase (0-24)
cd <folder with my_generate_shifted_fields.py and lrgs.py, both patched>
sbatch <repo>/slurm/perlmutter_phases_lrgs_array.sbatch   # 3. shifted fields (reused if made before) + lrgs.py
```

- Folders: subsamples in `$PSCRATCH/lrg_hods_envfix/subsamples/`, catalogs and
  results in `$PSCRATCH/lrg_hods_phases_envfix/phNNN/`. The earlier, unfixed run
  stays in `$PSCRATCH/lrg_hods_phases/` (`OUTROOT=` selects it in every script).
- ICs: the public `<AbacusSummit root>/ic/<sim>/ic_dens_N576.asdf`, symlinked
  into `$PSCRATCH/AbacusSummit/<sim>/ic/`. `slurm/globus_fetch_ic.sh` is only
  needed for a box whose IC is not on disk.
- Step 0 keeps the env self-contained. A conda env searches
  `~/.local/lib/python3.11/site-packages` *before* its own packages, so a stale
  package there shadows the env: an old `coverage` (< 7.4) makes numba fail with
  `module 'coverage.types' has no attribute 'Tracer'`. The script therefore
  installs an activation hook that sets `PYTHONNOUSERSITE=1`, runs pip with
  `~/.local` hidden, and lists every package loaded from outside the env.
  It is safe to re-run: an existing env is reused, never recreated. (It is
  found by looking in conda's `envs_dirs`, not with `conda env list`, which
  fails when one of those folders is unreadable.) `CLEAR_PYTHONPATH=1` makes the
  hook unset `PYTHONPATH` too, if the check reports a package from there that
  fails to import or shadows the env's own. NERSC's `nersc_pymon` monitor,
  loaded at start-up through the system-wide `PYTHONPATH`, is reported as
  harmless.
- Step 2 activates `HOD_ENV` (default `abacus_envfix`) whatever
  `slurm/env.local.sh` names. Before anything runs it imports what the
  generation step imports and stops if that fails (exit 6) or if that
  abacusutils lacks the fix (exit 5). The
  fixed `prepare_sim` writes one extra `env_xcom_<i>_abacushod_localenv_new.h5`
  per slab; the step is skipped only when halo, particle and environment files
  are there for every slab. It takes `ROWS="1003 2155"` for more rows, and
  `CLEAN_SUBSAMPLES=1` frees the subsamples it created once the rows are written.
- Step 3 needs the two patches in `patches/`: `--ic/--out/--axes` for
  `my_generate_shifted_fields.py` and `--ph/--path/--pathD` for `lrgs.py`.
  Without those options both scripts behave exactly as before.
  - The shifted fields depend only on the initial conditions, so fields made
    earlier are linked in (`FIELDS_FROM`, and `PH000_FIELDS` for ph000) and a
    task takes minutes. Without them the generator runs: a whole CPU node,
    ~1–1.5 h, 306 GiB peak.
  - Outputs: `phNNN/results/results{,_RSD}_AbacusBase_c=0_ph=NNN_hod=1003_z=0.5000_Nmesh_512*.npy`.
- Plots of n̄P_err over the phases (the compare_perr.py quantities and fit,
  with the phase scatter):
  `python phase_perr.py $PSCRATCH/lrg_hods_phases_envfix --row 1003 --nmesh 512`
  writes `perr_hod1003_N512_{mean,bins,phases,fits,spikes}.png/.pdf` and
  `_summary.txt`. Single-bin spikes are found, left out of the fits and shown
  in `_spikes`; with the fix there should be none.
- `slab_profile.py CATALOG...` folds the galaxy density with period L/34 along
  x, y, z (all, centrals, satellites) and prints the first-harmonic amplitude;
  `spike_scan.py RESULTS_DIR --ph 0 --nmesh 512` measures the 34/68 k_f excess
  of every row against its assembly-bias parameters.
- More rows on all phases: `bash slurm/submit_rows_phases.sh 4259 5477 2993`
  checks the setup, then submits the catalog job and, after it, the lrgs.py job
  for the phases where a catalog or a result of those rows is still missing
  (`DRY_RUN=1` only reports). Running it again resubmits only what is left.
- Many rows on one box:
  `python rows_perr.py $PSCRATCH/lrg_hods_phases_envfix/ph000/results --ph 0 --nmesh 512`
  writes `rows_ph000_N512_perr` (one panel per row: n̄P_err in real space and
  per μ bin with the fit_perr.py fit), `rows_ph000_N512_beta1` (β1(k)/b1 per
  row) as PNG and PDF, and `rows_ph000_N512.csv`.
  - b1 is the k → 0 limit of the real-space β1 (lrgs.py's real-space model has
    no δ_Z term): a0 of a0 + a2 k² fitted to k ≤ 0.1 with the noise weights of
    arXiv:1811.10640, quoted ± noise ± half the range over five fit choices.
    In redshift space the same limit is b1 − 1, printed per μ bin as a check.
  - The bins at multiples of 34 k_f are compared with their neighbours for
    every row. `--old DIR` adds a before/after figure for the rows found in
    both (`rows_..._old_hodNNNNNN`).
- `python plot_b1_nbar.py rows_ph000_N512.csv --out b1_nbar_ph000_N512` plots
  b1 against n̄ for the rows of that CSV. Reference samples are drawn as a band
  (b1 ± 1σ) crossed by a line (n̄); the default ones are the three DESI DR1 LRG
  bins of Chudaykin, Ivanov & Philcox (arXiv:2507.13433: n̄ from their Table II,
  b1 from their Fig. 10). `--ref LABEL Z NBAR B1 ERR_LO ERR_HI` replaces them.
  The rows' error bars are drawn at true size and are smaller than the symbols
  for the 27 rows, so a lower panel shows the size of each error
  (`--no-err-panel` drops it; `--err-scale 10` enlarges the bars, with a note).

### Bispectrum multipoles B0, B2, B4 on the phase boxes

`bk_multipoles.py` measures the redshift-space bispectrum multipoles of a
catalog with the estimator and binning of the PT-challenge analyses (Ivanov et
al. arXiv:2110.10161 and 2302.04414, used unchanged in Bakx et al.
arXiv:2507.22110):

- B_ℓ(k1, k2, k3) = (2ℓ+1)/N_T Σ over closed triangles of V² δ(q1) δ(q2) δ(q3)
  L_ℓ(μ1), with μ1 the angle between the **largest** side k1 and the line of
  sight (eq. 3.4 of 2302.04414, eq. 93 of 2507.22110), summed exactly with FFTs
  (Scoccimarro 2015).
- Bins of 0.01 h/Mpc from 0.01 to 0.20, `[lo, hi)`, ordered k1 ≥ k2 ≥ k3; a
  triangle bin is kept when its bin centres close. That is 805 bins (357 with
  k1 < 0.15, the range the paper uses for B2 and B4; 62 below 0.08).
- Density grid: CIC on 512³ cells with interlacing, divided by the window.
- As in the papers, the shot noise is **not** subtracted from B. Its Poisson
  prediction, from the measured power with the same triangle and Legendre
  weights, is stored next to it (`B*_shot`).
- The file also holds the effective k of every side, the triangle counts,
  `lmean4` = 9⟨L4(μ1)⟩ over the triangles of each bin (not zero on a cubic grid:
  the leakage that the paper's "discreteness weights" absorb; the ℓ = 2 mean
  vanishes by symmetry), and P0, P2, P4 in bins of 0.01.

```bash
python bk_multipoles.py --selftest        # about 15 s; see below
cd /pscratch/sd/j/jsull/qso_sbp/old_lrgs/ctest1
TEST_ONLY=1 sbatch -q debug -t 00:15:00 slurm/perlmutter_bk_phases.sbatch   # self-test + ph000
sbatch slurm/perlmutter_bk_phases.sbatch                                    # all 25 phases, row 4259
```

The job (one CPU node, about 15 minutes) runs the self-test, then ph000 alone,
then the other phases eight at a time, then `--combine` (mean and box-to-box
scatter, table and figure) and packs a small tar. It stops at the first step
that fails, and a resubmission redoes only what is missing. `ROWS`, `PHASES`,
`LOS` (x and y use the stored velocities), `SPACE=both` (adds the real-space
B0) and `KMAX` are settings; see the header of the job script.

Checks:

- `--selftest`: the FFT sums against a direct sum over all closed triangles of
  a small grid (to 1e-14); painted modes against exact Fourier sums over the
  points; Poisson points (B0 = 1/n̄², B2 = 0, B4 = `lmean4`/n̄², and B − B_shot
  = 0); the catalog reader; and, where PolyBin3D is installed,
  `BSpec.Bk_ideal(discreteness_correction=False)` (agreement 8e-13).
- On ph000 the job compares the redshift-space P(k, μ) of the same density
  grid with the `P_true` column of that catalog's lrgs.py result. On a mock the
  two agree to 0.1 % per bin.
