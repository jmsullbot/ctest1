#!/bin/bash
# The 10500-row LRG HOD run on an AbacusSummit SMALL box (500 Mpc/h), redone
# with the abacusutils that has the local-environment fix (PR #207 and #208, on
# GitHub main since 2026-04-14, in no release up to v2.1.2). ONE job does it
# all: prepare_sim for the box (skipped when its subsamples are complete), then
# every row of the table, in NSHARDS consecutive pieces.
#
#   bash slurm/setup_env_envfix.sh                  # once: the env abacus_envfix
#   sbatch slurm/perlmutter_small_envfix.sbatch
#
# Is the rerun needed at all? Only if this box's halo catalog is split into
# several files. The job prints the number ("... for N slabs"). With ONE file
# the earlier code already saw every neighbour, so the earlier catalogs have no
# slab pattern and this run only reproduces them. Check before submitting:
#   ls <sim_dir>/<sim_name>/halos/z0.500/halo_info/*.asdf | wc -l
#
# Everything goes to NEW folders; the earlier run ($PSCRATCH/lrg_hods_small) is
# neither read nor overwritten:
#   $SUBSAMPLE_DIR/<sim>/z0.500/              subsamples, with environment files
#   $OUTDIR/catalogs/NNNNNN.npy               galaxy catalogs, named by table row
#   $OUTDIR/lrg_hods_small_rows<a>-<b>.hdf5   metadata, one file per piece
#   $OUTDIR/config_envfix.yaml                the config this run used
# Resubmitting continues: pieces that finished are skipped.
#
# Settings (--export=ALL,VAR=...):
#   CONFIG           base config (default config/lrg_hod_small.yaml); only
#                    subsample_dir is replaced, in a copy
#   OUTDIR           default $PSCRATCH/lrg_hods_small_envfix
#   SUBSAMPLE_DIR    default $PSCRATCH/lrg_hods_envfix/subsamples (shared with the
#                    base boxes; every sim has its own folder there)
#   HOD_ENV          conda env with the fixed abacusutils (default abacus_envfix).
#                    It is activated here even if slurm/env.local.sh names another.
#   NSHARDS          number of pieces (default 4, the same files as the earlier run)
#   PARAMS           parameter table (default lrg_params_eq74.npy)
#   FORCE_PREPARE=1  rerun prepare_sim even if the subsamples are complete
#   FORCE_SHARDS=1   redo pieces that finished before
#   PROGRESS_SEC     seconds between "[prepare_sim ...]" lines (default 120)
#   ALLOW_UNFIXED=1  run with an abacusutils that lacks the fix (not recommended)
#   KEEP_USER_SITE=1 do not hide ~/.local site-packages from the HOD env
#SBATCH -J lrg_small_envfix
# Uncomment and set if you have more than one NERSC allocation; with a
# single default allocation SLURM picks it automatically.
##SBATCH -A <your_allocation>
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -c 256
#SBATCH -t 03:00:00          # prepare_sim: minutes; the rows: not measured, see the log
#SBATCH -o lrg_small_envfix_%j.out

# Resolves REPO_DIR (cd's there) and activates the env of slurm/env.local.sh, or
# exits with setup instructions.
if   [[ -f "${SLURM_SUBMIT_DIR:-$PWD}/slurm/_common.sh" ]]; then
    source "${SLURM_SUBMIT_DIR:-$PWD}/slurm/_common.sh"
elif [[ -f "${SLURM_SUBMIT_DIR:-$PWD}/_common.sh" ]]; then
    source "${SLURM_SUBMIT_DIR:-$PWD}/_common.sh"
elif [[ -n "${REPO_DIR:-}" && -f "$REPO_DIR/slurm/_common.sh" ]]; then
    source "$REPO_DIR/slurm/_common.sh"
else
    echo "ERROR: cannot locate slurm/_common.sh. Submit from the repo root," >&2
    echo "       or use: sbatch --export=ALL,REPO_DIR=/path/to/ctest1 ..." >&2
    exit 1
fi

# ---- the env with the fixed abacusutils, whatever slurm/env.local.sh activated
HOD_ENV="${HOD_ENV:-abacus_envfix}"
if [[ "${CONDA_DEFAULT_ENV:-}" != "$HOD_ENV" && "${CONDA_PREFIX:-}" != "$HOD_ENV" ]]; then
    if ! declare -F conda >/dev/null; then
        echo "ERROR: need conda env '$HOD_ENV', but conda is not set up in this job" >&2
        echo "       (ENV_READY=1 in slurm/env.local.sh?). Activate '$HOD_ENV' there, or set HOD_ENV." >&2
        exit 1
    fi
    set +u
    conda activate "$HOD_ENV" || {
        echo "ERROR: cannot activate conda env '$HOD_ENV'. Create it once on a login node:" >&2
        echo "         bash slurm/setup_env_envfix.sh" >&2
        exit 1
    }
    set -u
    echo "HOD env    : $HOD_ENV  ($(command -v python))"
fi
# A conda env puts ~/.local site-packages BEFORE its own, so a stale package there
# shadows the env's (an old coverage breaks numba at import). Keep them out.
if [[ "${KEEP_USER_SITE:-0}" != 1 ]]; then export PYTHONNOUSERSITE=1; fi
# Check the env now, with everything the GENERATION step imports (numba,
# Corrfunc), so that a broken env stops the job here and not after prepare_sim.
FIXED=1
rc=0
python - <<'EOF' || rc=$?
import sys
import abacusnbody
from abacusnbody.hod import prepare_sim
from abacusnbody.hod.abacus_hod import AbacusHOD  # noqa: F401
ok = hasattr(prepare_sim, "load_env_halos")
print("abacusutils: %s   local-environment fix (PR #207): %s" % (abacusnbody.__version__, "yes" if ok else "NO"))
sys.exit(0 if ok else 10)
EOF
if (( rc != 0 && rc != 10 )); then
    echo "ERROR: conda env '$HOD_ENV' cannot import AbacusHOD (traceback above). Nothing was run." >&2
    echo "       On a login node:  bash slurm/setup_env_envfix.sh" >&2
    echo "       It is safe to re-run: it completes the install, tests every import and says" >&2
    echo "       which package fails and where it is loaded from." >&2
    exit 6
fi
if (( rc == 10 )); then
    if [[ "${ALLOW_UNFIXED:-0}" == 1 ]]; then
        echo "WARNING: ALLOW_UNFIXED=1: running WITHOUT the local-environment fix."
        FIXED=0
    else
        echo "ERROR: the abacusutils in this env lacks the local-environment fix. Create the" >&2
        echo "       fixed env with  bash slurm/setup_env_envfix.sh   (ALLOW_UNFIXED=1 runs anyway.)" >&2
        exit 5
    fi
fi

CONFIG="${CONFIG:-config/lrg_hod_small.yaml}"
OUTDIR="${OUTDIR:-$PSCRATCH/lrg_hods_small_envfix}"
SUBSAMPLE_DIR="${SUBSAMPLE_DIR:-$PSCRATCH/lrg_hods_envfix/subsamples}"
NSHARDS="${NSHARDS:-4}"
PARAMS="${PARAMS:-lrg_params_eq74.npy}"
[[ -f $CONFIG ]] || { echo "ERROR: no config $CONFIG (submit from the repo root, or set CONFIG=)" >&2; exit 2; }
[[ -f $PARAMS ]] || { echo "ERROR: no parameter table $PARAMS" >&2; exit 2; }
# never touch the earlier run: checked before anything is created or written
if [[ "$(readlink -m "$OUTDIR")" == "$(readlink -m "${PSCRATCH:-/nonexistent}/lrg_hods_small")" ]]; then
    echo "ERROR: OUTDIR is the earlier run's folder ($OUTDIR); this job never writes there." >&2; exit 2
fi
mkdir -p "$OUTDIR"

# The config for this run: CONFIG with subsample_dir replaced (prepare_sim joins
# it to the sim name as a string, hence the trailing slash).
CFG="$OUTDIR/config_envfix.yaml"
read -r SIM SIM_DIR SUB_DIR ZDIR NROWS < <(python - "$CONFIG" "$CFG" "$SUBSAMPLE_DIR" "$PARAMS" <<'EOF'
import sys, yaml
import numpy as np
src, dst, sub, params = sys.argv[1:5]
cfg = yaml.safe_load(open(src))
s = cfg["sim_params"]
s["subsample_dir"] = sub.rstrip("/") + "/"
with open(dst, "w") as fh:
    fh.write("# generated from %s with subsample_dir = %s\n" % (src, s["subsample_dir"]))
    yaml.safe_dump(cfg, fh, sort_keys=False)
print(s["sim_name"], s["sim_dir"].rstrip("/"), s["subsample_dir"].rstrip("/"),
      "z%.3f" % float(s.get("z_mock", 0.5)), len(np.load(params)))
EOF
)
[[ -n "${SIM:-}" && -n "${SIM_DIR:-}" && -n "${NROWS:-}" ]] || { echo "ERROR: could not read $CONFIG / $PARAMS" >&2; exit 2; }
echo "=== $SIM  ($(date))"
echo "rows: $NROWS in $NSHARDS pieces   config: $CFG   subsamples: $SUB_DIR   output: $OUTDIR"

# 1. Is the box on disk?
missing=0
for d in halo_info halo_rv_A field_rv_A; do
    [[ -d "$SIM_DIR/$SIM/halos/$ZDIR/$d" ]] || { echo "MISSING: $SIM_DIR/$SIM/halos/$ZDIR/$d"; missing=1; }
done
(( missing )) && { echo "ERROR: $SIM is not fully on disk under $SIM_DIR." >&2; exit 3; }

# 2. prepare_sim, unless this box's subsamples are complete: one halo file, one
#    particle file and (with the fix) one environment file per halo_info file
SUBS="$SUB_DIR/$SIM/$ZDIR"
count() { if [[ -d $1 ]]; then find "$1" -maxdepth 1 -name "$2" | wc -l; else echo 0; fi; }   # 0 for a folder not there yet
n_slab="$(count "$SIM_DIR/$SIM/halos/$ZDIR/halo_info" '*.asdf')"
n_h="$(count "$SUBS" 'halos_xcom_*_new.h5')"
n_p="$(count "$SUBS" 'particles_xcom_*_new.h5')"
n_e="$(count "$SUBS" 'env_xcom_*_abacushod_localenv_new.h5')"
echo "subsamples in $SUBS: $n_h halo, $n_p particle, $n_e environment files for $n_slab slabs"
if (( n_slab == 1 )); then
    echo "NOTE: this box's halo catalog is ONE file. The unfixed code already saw every"
    echo "      neighbour in such a box, so the earlier catalogs have no slab pattern and"
    echo "      this run reproduces them (same statistics). It is not needed for the fix."
fi
complete=0
if (( n_slab > 0 && n_h == n_slab && n_p == n_slab )) && { (( FIXED == 0 )) || (( n_e == n_slab )); }; then complete=1; fi
if (( FIXED == 1 && n_h > 0 && n_e == 0 )) && [[ "${FORCE_PREPARE:-0}" != 1 ]]; then
    echo "ERROR: $SUBS holds subsamples without environment files: they come from the" >&2
    echo "       unfixed code. Use a new SUBSAMPLE_DIR, or FORCE_PREPARE=1 to overwrite them." >&2
    exit 3
fi
if (( complete )) && [[ "${FORCE_PREPARE:-0}" != 1 ]]; then
    echo "subsamples complete: skipping prepare_sim (FORCE_PREPARE=1 to redo)"
else
    t0=$SECONDS
    # abacusutils main reports through Python logging, which stays silent here:
    # print our own heartbeat while prepare_sim runs
    (
        sp=""; trap '[[ -n "$sp" ]] && kill "$sp" 2>/dev/null; exit 0' TERM
        while :; do
            sleep "${PROGRESS_SEC:-120}" & sp=$!
            wait "$sp"
            echo "[prepare_sim $(( (SECONDS - t0) / 60 )) min] $(count "$SUBS" 'halos_xcom_*_new.h5') of $n_slab slabs written"
        done
    ) &
    monitor=$!
    rc=0
    python generate_lrg_hods.py --prepare_only --path2config "$CFG" || rc=$?
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    (( rc == 0 )) || { echo "ERROR: prepare_sim failed for $SIM (exit $rc)" >&2; exit "$rc"; }
    n_h="$(count "$SUBS" 'halos_xcom_*_new.h5')"
    n_e="$(count "$SUBS" 'env_xcom_*_abacushod_localenv_new.h5')"
    echo "prepare_sim done in $(( (SECONDS - t0) / 60 )) min; subsamples: $(du -sh "$SUBS" 2>/dev/null | cut -f1) ($n_h halo, $n_e environment files)"
    if (( n_h != n_slab )) || { (( FIXED == 1 )) && (( n_e != n_slab )); }; then
        echo "ERROR: prepare_sim wrote $n_h halo and $n_e environment files for $n_slab slabs in $SUBS" >&2; exit 4
    fi
    rm -f "$OUTDIR"/.piece_*_of_*.done          # new subsamples: every piece is redone
fi

# 3. the rows, piece by piece. The ranges are those of generate_lrg_hods.py
#    --shard/--nshards (the first NROWS % NSHARDS pieces get one extra row), so the
#    metadata files are named as in the earlier run.
base=$(( NROWS / NSHARDS )); rem=$(( NROWS % NSHARDS ))
for (( i = 0; i < NSHARDS; i++ )); do
    a=$(( i * base + (i < rem ? i : rem) ))
    b=$(( a + base + (i < rem ? 1 : 0) ))
    mark="$OUTDIR/.piece_${i}_of_${NSHARDS}.done"
    if [[ -f $mark && "${FORCE_SHARDS:-0}" != 1 ]]; then
        echo "piece $((i + 1)) of $NSHARDS (rows $a-$((b - 1))): finished earlier, skipped (FORCE_SHARDS=1 redoes it)"
        continue
    fi
    echo; echo "--- piece $((i + 1)) of $NSHARDS: rows $a-$((b - 1)), started $(date +%T)"
    t0=$SECONDS
    python generate_lrg_hods.py --path2config "$CFG" --params "$PARAMS" \
        --output "$OUTDIR/lrg_hods_small.hdf5" --Nthread 128 --start "$a" --end "$b"
    touch "$mark"
    echo "piece $((i + 1)) of $NSHARDS done in $(( (SECONDS - t0) / 60 )) min; catalogs so far: $(count "$OUTDIR/catalogs" '*.npy')"
done

# 4. the result
n_cat="$(count "$OUTDIR/catalogs" '*.npy')"
echo
if (( n_cat == NROWS )); then
    echo "=== $SIM done $(date): $n_cat catalogs in $OUTDIR/catalogs ($(du -sh "$OUTDIR/catalogs" | cut -f1))"
else
    echo "ERROR: $n_cat catalogs in $OUTDIR/catalogs, expected $NROWS" >&2
    exit 4
fi
