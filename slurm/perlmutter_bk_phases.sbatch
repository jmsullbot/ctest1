#!/bin/bash
# Bispectrum multipoles B0, B2, B4 of HOD catalogs on the 25 AbacusSummit_base_c000
# phase boxes, with bk_multipoles.py: the estimator and binning of the PT-challenge
# bispectrum papers (arXiv:2110.10161, 2302.04414), as used in arXiv:2507.22110.
# ONE job on one CPU node does everything, in this order, and stops at the first
# step that fails:
#
#   1. python bk_multipoles.py --selftest     (estimator against a direct sum over
#      triangles, the painting against exact Fourier sums, Poisson points, the
#      catalog reader). About 15 s.
#   2. The first phase (ph000) alone. Its redshift-space P(k, mu) is compared with
#      the P_true column of that catalog's lrgs.py result when it exists
#      (phNNN/results/): same catalog, same line of sight, so they must agree to a
#      fraction of a percent. A mismatch stops the job.
#   3. The other phases, NPAR at a time.
#   4. Mean and box-to-box scatter over the phases (--combine), and a small tar
#      of all results.
#
#   cd /pscratch/sd/j/jsull/qso_sbp/old_lrgs/ctest1
#   TEST_ONLY=1 sbatch -q debug -t 00:15:00 slurm/perlmutter_bk_phases.sbatch   # steps 1-2 only
#   sbatch slurm/perlmutter_bk_phases.sbatch                                    # everything
#
# Resubmitting is safe: a phase whose result exists is not redone.
#
# Per phase NNN and row R, in $OUTROOT/phNNN/bispectrum/:
#   bk_AbacusBase_c=0_ph=NNN_hod=R_z=0.5000_Nmesh_512_los_z.npz    everything
#   ..._los_z.txt       k1 k2 k3 (bin centres, k1 >= k2 >= k3), effective k, N_tri,
#                       B0 B0_shot B2 B2_shot B4 B4_shot   [(Mpc/h)^6]
#   ..._los_z_pk.txt    P0 P2 P4 in bins of 0.01 h/Mpc
#   ..._los_z.log
# and in $OUTROOT/bispectrum/:
#   bkmean_AbacusBase_c=0_hod=R_z=0.5000_Nmesh_512_los_z.{npz,txt,png,pdf}
#   bk_hodR_Nmesh_512_los_z.tar.gz
# The shot noise is NOT subtracted from B (as in the papers); B*_shot is its
# Poisson prediction from the measured power, so B - B_shot is available.
#
# Settings (VAR=... sbatch ..., or --export=ALL,VAR=...):
#   ROWS 4259 | PHASES "0 1 ... 24" | LOS z (x, y: from the stored velocities)
#   SPACE rsd (both: also the real-space B0; real)
#   KMIN 0.01 | KMAX 0.20 | DK 0.01      triangle bins (805 for the defaults)
#   NMESH 512                            density grid (CIC + interlacing)
#   OUTROOT $PSCRATCH/lrg_hods_phases_envfix   (catalogs in phNNN/catalogs/)
#   NPAR 8 phases at once | THREADS per phase (default: cores / NPAR, at most 32)
#   BK_ENV abacus_envfix    conda env with numpy (scipy, matplotlib if there)
#   TEST_ONLY=1             stop after step 2
#   SKIP_SELFTEST=1 | NO_LRGS_CHECK=1 | KEEP_USER_SITE=1
# One box takes about 2 minutes and 8 GiB (measured on 4 cores, 1.27e6 galaxies).
#SBATCH -J bk_phases
# Uncomment and set if you have more than one NERSC allocation; with a
# single default allocation SLURM picks it automatically.
##SBATCH -A <your_allocation>
#SBATCH -C cpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -c 256
#SBATCH -t 01:00:00
#SBATCH -o bk_phases_%j.out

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
set +e

# ---- the env to run in, whatever slurm/env.local.sh activated
BK_ENV="${BK_ENV:-abacus_envfix}"
if [[ "${CONDA_DEFAULT_ENV:-}" != "$BK_ENV" && "${CONDA_PREFIX:-}" != "$BK_ENV" ]]; then
    if ! declare -F conda >/dev/null; then
        echo "ERROR: need conda env '$BK_ENV', but conda is not set up in this job" >&2
        echo "       (ENV_READY=1 in slurm/env.local.sh?). Activate it there, or set BK_ENV." >&2
        exit 1
    fi
    set +u
    conda activate "$BK_ENV" || {
        echo "ERROR: cannot activate conda env '$BK_ENV' (BK_ENV=<name or prefix> selects another;" >&2
        echo "       any env with numpy will do)." >&2
        exit 1
    }
    set -u
    echo "BK env     : $BK_ENV  ($(command -v python))"
fi
# A conda env puts ~/.local site-packages BEFORE its own; keep them out.
if [[ "${KEEP_USER_SITE:-0}" != 1 ]]; then export PYTHONNOUSERSITE=1; fi

BK="$REPO_DIR/bk_multipoles.py"
if [[ ! -f $BK ]]; then echo "ERROR: $BK not found (copy bk_multipoles.py into the repo root)" >&2; exit 2; fi
python - <<'EOF' || { echo "ERROR: conda env '$BK_ENV' cannot import numpy (traceback above). Nothing was run." >&2; exit 6; }
import numpy
try:
    import scipy
    s = "scipy %s (threaded FFTs)" % scipy.__version__
except ImportError:
    s = "no scipy (numpy FFTs, one thread)"
try:
    import matplotlib
    m = "matplotlib %s" % matplotlib.__version__
except ImportError:
    m = "no matplotlib (no figure; the tables are written all the same)"
print("numpy %s, %s, %s" % (numpy.__version__, s, m))
EOF

ROWS="${ROWS:-4259}"
PHASES="${PHASES:-$(seq -s ' ' 0 24)}"
LOS="${LOS:-z}"
SPACE="${SPACE:-rsd}"
NMESH="${NMESH:-512}"
KMIN="${KMIN:-0.01}"; KMAX="${KMAX:-0.20}"; DK="${DK:-0.01}"
OUTROOT="${OUTROOT:-$PSCRATCH/lrg_hods_phases_envfix}"
LRGS_NMESH="${LRGS_NMESH:-512}"
if [[ -n ${SLURM_JOB_ID:-} ]]; then NCPU="$(nproc)"; NPAR="${NPAR:-8}"; else NCPU=8; NPAR="${NPAR:-1}"; fi
THREADS="${THREADS:-$(( NCPU / NPAR ))}"
if (( THREADS > 32 )); then THREADS=32; fi
if (( THREADS < 1 )); then THREADS=1; fi
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
SUFFIX=""
if [[ $SPACE != rsd ]]; then SUFFIX="_$SPACE"; fi
case "$LOS" in x|y|z) ;; *) echo "ERROR: LOS must be x, y or z" >&2; exit 2;; esac
case "$SPACE" in rsd|real|both) ;; *) echo "ERROR: SPACE must be rsd, real or both" >&2; exit 2;; esac

echo "rows       : $ROWS"
echo "phases     : $PHASES"
echo "catalogs   : $OUTROOT/phNNN/catalogs/"
echo "bins       : $KMIN to $KMAX in steps of $DK h/Mpc; line of sight $LOS; space $SPACE; Nmesh $NMESH"
echo "parallel   : $NPAR phases at once, $THREADS threads each"

name() { echo "bk_AbacusBase_c=0_ph=$1_hod=$2_z=0.5000_Nmesh_${NMESH}_los_${LOS}${SUFFIX}"; }

# one PHASE ROW [fatal]: measure one catalog. 0 = measured, 3 = the result was already
# there (nothing run, its log untouched), 2 = no catalog, anything else = failed.
one() {
    local ph row fatal d cat out t f
    local -a chk=() extra=()
    ph="$(printf %03d "$((10#$1))")"
    row="$2"
    fatal="${3:-}"
    d="$OUTROOT/ph$ph"
    cat="$d/catalogs/$(printf %06d "$row").npy"
    out="$d/bispectrum/$(name "$ph" "$row")"
    if [[ -s $out.npz ]]; then return 3; fi
    if [[ ! -s $cat ]]; then return 2; fi
    mkdir -p "$d/bispectrum"
    if [[ ${NO_LRGS_CHECK:-0} != 1 ]]; then
        t="c=0_ph=${ph}_hod=${row}_z=0.5000_Nmesh_${LRGS_NMESH}"
        f="$d/results/results_RSD_AbacusBase_${t}_axisrsd_2.npy"
        if [[ $SPACE != real && $LOS == z && -s $f ]]; then chk+=("$f"); fi
        f="$d/results/results_AbacusBase_$t.npy"
        if [[ $SPACE != rsd && -s $f ]]; then chk+=("$f"); fi
    fi
    if (( ${#chk[@]} > 0 )); then
        extra+=(--check-lrgs "${chk[@]}")
        if [[ -n $fatal ]]; then extra+=(--check-fatal); fi
    fi
    python "$BK" --catalog "$cat" --out "$out" --los "$LOS" --space "$SPACE" --nmesh "$NMESH" \
        --kmin "$KMIN" --kmax "$KMAX" --dk "$DK" --workers "$THREADS" ${extra[@]+"${extra[@]}"} > "$out.log" 2>&1
}

report() {   # report PHASE ROW RC
    local ph out
    ph="$(printf %03d "$((10#$1))")"
    out="$OUTROOT/ph$ph/bispectrum/$(name "$ph" "$2")"
    case "$3" in
        0) echo "ph$ph row $2: $(tail -n 1 "$out.log" 2>/dev/null | sed 's/; wrote .*//')";;
        3) echo "ph$ph row $2: result already there";;
        2) echo "ph$ph row $2: NO CATALOG ($OUTROOT/ph$ph/catalogs/$(printf %06d "$2").npy)";;
        *) echo "ph$ph row $2: FAILED (exit $3); last lines of $out.log:"; tail -n 5 "$out.log" 2>/dev/null | cut -c1-260 | sed 's/^/    /';;
    esac
}

# ---- 1. self-test
if [[ ${SKIP_SELFTEST:-0} != 1 ]]; then
    echo; echo "=== 1. self-test of bk_multipoles.py"
    python "$BK" --selftest --workers "$THREADS" || {
        echo "ERROR: the self-test failed. Nothing was measured." >&2; exit 3; }
fi

# ---- 2. the first phase alone, with the comparison against lrgs.py
read -r FIRST REST <<< "$PHASES"
P1="$(printf %03d "$((10#$FIRST))")"
echo; echo "=== 2. ph$P1 first"
nfail=0
for row in $ROWS; do
    one "$FIRST" "$row" fatal; rc=$?
    report "$FIRST" "$row" "$rc"
    log="$OUTROOT/ph$P1/bispectrum/$(name "$P1" "$row").log"
    if (( rc == 0 || rc == 3 )); then
        grep -h -E "RSD shift|lrgs check|WARNING" "$log" 2>/dev/null | cut -c1-260 | sed 's/^/    /'
        if ! grep -q "lrgs check" "$log" 2>/dev/null; then
            echo "    NOTE: ph$P1 row $row was not compared with lrgs.py (no result file of it in $OUTROOT/ph$P1/results/)"
        fi
    else
        nfail=$((nfail + 1))
    fi
done
if (( nfail > 0 )); then
    echo "ERROR: the first phase (ph$P1) failed for $nfail row(s). It must work before the others are" >&2
    echo "       started, so nothing else was run. (PHASES=\"1 2 ...\" starts with another phase.)" >&2
    exit 4
fi
if [[ ${TEST_ONLY:-0} == 1 ]]; then
    echo; echo "TEST PASSED: self-test ok and ph$P1 measured (lines above). Submit again without TEST_ONLY for all phases."
    exit 0
fi

# ---- 3. the other phases, NPAR at a time
echo; echo "=== 3. the other phases"
tmp="$(mktemp -d)"
running=0
for ph in $REST; do
    for row in $ROWS; do
        ( one "$ph" "$row"; echo $? > "$tmp/$((10#$ph))_$row.rc" ) &
        running=$((running + 1))
        if (( running >= NPAR )); then wait -n; running=$((running - 1)); fi
    done
done
wait
nbad=0
for ph in $REST; do
    for row in $ROWS; do
        rc="$(cat "$tmp/$((10#$ph))_$row.rc" 2>/dev/null || echo 99)"
        report "$ph" "$row" "$rc"
        if [[ $rc != 0 && $rc != 3 ]]; then nbad=$((nbad + 1)); fi
    done
done
rm -rf "$tmp"

# ---- 4. mean over the phases, and a tar of everything
echo; echo "=== 4. mean over the phases"
mkdir -p "$OUTROOT/bispectrum"
for row in $ROWS; do
    files=()
    pat="$(name "[0-9][0-9][0-9]" "$row")"          # a glob pattern: left unquoted below
    for f in "$OUTROOT"/ph[0-9][0-9][0-9]/bispectrum/$pat.npz; do
        if [[ -s $f ]]; then files+=("$f"); fi
    done
    echo "row $row: ${#files[@]} phase results"
    mean="bkmean_AbacusBase_c=0_hod=${row}_z=0.5000_Nmesh_${NMESH}_los_${LOS}${SUFFIX}"
    if (( ${#files[@]} >= 2 )); then
        python "$BK" --combine "${files[@]}" --out "$OUTROOT/bispectrum/$mean" || nbad=$((nbad + 1))
    fi
    tarf="$OUTROOT/bispectrum/bk_hod${row}_Nmesh_${NMESH}_los_${LOS}${SUFFIX}.tar.gz"
    ( cd "$OUTROOT" && find ph[0-9][0-9][0-9]/bispectrum bispectrum -maxdepth 1 \
          \( -name "$pat.*" -o -name "${pat}_pk.txt" -o -name "$mean.*" -o -name "${mean}_pk.txt" \) -print0 \
          | tar -czf "$tarf" --null -T - ) && echo "packed: $tarf ($(du -h "$tarf" | cut -f1))"
done
grep -l "WARNING" "$OUTROOT"/ph[0-9][0-9][0-9]/bispectrum/*.log 2>/dev/null | sed 's/^/log with a WARNING: /'
if (( nbad > 0 )); then
    echo "DONE WITH PROBLEMS: $nbad phase/row task(s) failed or had no catalog (listed above). Resubmit to redo only those."
    exit 1
fi
echo "ALL DONE"
