#!/bin/bash
# Catalogs and lrgs.py results for some HOD rows on the 25 base phase boxes, made
# with the fixed environment. Run on a login node:
#
#   bash slurm/submit_rows_phases.sh 4259 5477 2993
#   DRY_RUN=1 bash slurm/submit_rows_phases.sh 4259 5477 2993     # report only
#
# It looks at what exists under $PSCRATCH/lrg_hods_phases_envfix/phNNN/ and
# submits only what is missing:
#   1. slurm/perlmutter_phases_hod_array.sbatch for the phases that lack a catalog
#      of one of the rows (3 h; 5 h if a box still needs prepare_sim);
#   2. slurm/perlmutter_phases_lrgs_array.sbatch for the phases that lack a result,
#      to start after job 1 and after any lrgs_phases job still queued or running
#      (two jobs must not set up a phase's shifted_fields at the same time).
# Nothing is submitted if a check fails, or while a catalog job (lrg_phases) of
# yours is still queued or running, so running it twice does not double the work.
# After a failure, run it again: only the unfinished phases are resubmitted.
#
# The lrgs job needs the folder with the patched my_generate_shifted_fields.py and
# lrgs.py as its submit directory. SCRIPTS=/that/folder sets it; otherwise it is
# the folder the earlier completed lrgs jobs ran in (sacct), else a search of
# $PSCRATCH.
#
# PHASES="0 1 2" limits the phases; OUTROOT, SUBSAMPLE_DIR and IC_ROOT as in the
# two job scripts.

if [[ $# -eq 0 ]]; then echo "usage: bash $0 ROW [ROW ...]" >&2; exit 2; fi
ROWS="$*"
NR=$#
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P="${OUTROOT:-$PSCRATCH/lrg_hods_phases_envfix}"
SUB="${SUBSAMPLE_DIR:-$PSCRATCH/lrg_hods_envfix/subsamples}"
ICR="${IC_ROOT:-$PSCRATCH/AbacusSummit}"
HJOB="$R/slurm/perlmutter_phases_hod_array.sbatch"
LJOB="$R/slurm/perlmutter_phases_lrgs_array.sbatch"

D="${SCRIPTS:-}"
if [[ -z $D ]]; then
    D="$(sacct -X -S 2026-11-24 -n -o JobName%20,State%12,WorkDir%250 2>/dev/null \
         | awk '$1 ~ /lrgs/ && $2 == "COMPLETED" {print $3}' | sort | uniq -c | sort -rn | awk 'NR==1 {print $2}')"
fi
if [[ -z $D ]]; then
    D="$(dirname "$(find "$PSCRATCH" -maxdepth 6 -name lrgs.py -exec grep -l -- "'--pathD'" {} + 2>/dev/null | head -1)")"
fi
echo "rows: $ROWS"
echo "scripts folder: $D"

HA=""; LA=""; nh=0; nl=0; nsub=0; nic=0
for i in ${PHASES:-$(seq 0 24)}; do
    p="$(printf %03d "$((10#$i))")"; c=0; r=0
    for row in $ROWS; do
        t="c=0_ph=${p}_hod=${row}_z=0.5000_Nmesh_${NMESH:-512}"
        if [[ -s "$P/ph$p/catalogs/$(printf %06d "$row").npy" ]]; then c=$((c + 1)); fi
        if [[ -s "$P/ph$p/results/results_AbacusBase_$t.npy" && -s "$P/ph$p/results/results_RSD_AbacusBase_${t}_axisrsd_2.npy" ]]; then
            r=$((r + 1))
        fi
    done
    if (( c != NR )); then
        HA="$HA,$((10#$i))"; nh=$((nh + 1))
        n="$(find "$SUB/AbacusSummit_base_c000_ph$p/z0.500" -maxdepth 1 -name 'env_xcom_*_abacushod_localenv_new.h5' 2>/dev/null | wc -l)"
        if (( n == 34 )); then nsub=$((nsub + 1)); fi
    fi
    if (( r != NR )); then
        LA="$LA,$((10#$i))"; nl=$((nl + 1))
        if [[ -s "$ICR/AbacusSummit_base_c000_ph$p/ic/ic_dens_N576.asdf" ]]; then nic=$((nic + 1)); fi
    fi
done
HA="${HA#,}"; LA="${LA#,}"
echo "phases that still need catalogs: $nh (${HA:-none}); of these, $nsub have their subsamples"
echo "phases that still need lrgs.py:  $nl (${LA:-none})"
if (( nsub == nh )); then TL=03:00:00; else TL=05:00:00; fi

ok=1
chk() { if (( ${2:-0} >= $3 )); then echo "ok    $1"; else echo "FAIL  $1 (found ${2:-0}, need $3)"; ok=0; fi; }
chk "my_generate_shifted_fields.py there and patched" "$(grep -c -- "'--out'" "$D/my_generate_shifted_fields.py" 2>/dev/null)" 1
chk "lrgs.py there and patched"                        "$(grep -c -- "'--pathD'" "$D/lrgs.py" 2>/dev/null)" 1
chk "catalog job script uses the fixed env"            "$(grep -c abacus_envfix "$HJOB" 2>/dev/null)" 1
chk "lrgs job script is the envfix version"            "$(grep -c lrg_hods_phases_envfix "$LJOB" 2>/dev/null)" 2
chk "IC linked for every phase that needs lrgs.py"     "$nic" "$nl"
busy="$(squeue -u "$USER" -h -o "%F %j" 2>/dev/null | awk '$2 == "lrg_phases" {print $1}' | sort -u | tr '\n' ' ')"
if [[ -n $busy ]]; then echo "FAIL  a catalog job of yours is still queued or running ($busy): nothing submitted"; ok=0; fi

if [[ -z $LA ]]; then
    echo "nothing to do: every catalog and result file of these rows is there"
    exit 0
fi
if (( ok == 0 )); then exit 1; fi
if [[ ${DRY_RUN:-0} == 1 ]]; then echo "DRY_RUN=1: nothing submitted"; exit 0; fi

dep=""
if [[ -n $HA ]]; then
    hj="$(cd "$R" && ROWS="$ROWS" sbatch --parsable --array="$HA" -t "$TL" slurm/perlmutter_phases_hod_array.sbatch)"
    if [[ -z $hj ]]; then echo "FAIL  the catalog job was not accepted: nothing else submitted"; exit 1; fi
    echo "catalogs: job $hj, phases $HA, time limit $TL"
    dep="afterany:${hj%%;*}"
fi
for o in $(squeue -u "$USER" -h -o "%F %j" 2>/dev/null | awk '$2 == "lrgs_phases" {print $1}' | sort -u); do
    dep="${dep:+$dep,}afterany:$o"
done
lj="$(cd "$D" && ROWS="$ROWS" sbatch --parsable --array="$LA" ${dep:+--dependency=$dep} "$LJOB")"
if [[ -z $lj ]]; then echo "FAIL  the lrgs job was not accepted"; exit 1; fi
echo "lrgs.py:  job $lj, phases $LA${dep:+, starts after $dep}"
