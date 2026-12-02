#!/bin/bash
# Group 1 (bias correction, ECMWF only) on the full ICPAC mask, all on the parallel partition.
#   bash group1_bias_correction/submit_group1.sh           # extraction (once) + 72 cell jobs + 16 online jobs + report
#   CALIB_TABLE=features bash ...                          # quick run on the 1-in-4 table
# Run from the repository root (the folder holding calib/), in the climate_dell environment.
set -euo pipefail
PART=${PART:-parallel}
export CALIB_TABLE=${CALIB_TABLE:-features_full}
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXP=/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1
TAG=$([[ "$CALIB_TABLE" == *_full ]] && echo full || echo quarter)
LOG=$EXP/calibration/logs/group1_$TAG
mkdir -p "$LOG"
PY="cd $REPO && python -u -m calib"
dep=""
if [ ! -f "$EXP/calibration/columns_$TAG/month_12/cases.json" ]; then
  ex=$(sbatch --parsable -p "$PART" --array=1-12 --cpus-per-task=4 --mem=16G --time=6:00:00 -J g1EXT \
       -o "$LOG/extract_%a.log" --wrap "$PY.extract_columns --month \$SLURM_ARRAY_TASK_ID")
  dep="--dependency=afterok:$ex"
  echo "column extraction: $ex"
fi
# 72 per-cell jobs: task t -> month 1 + t/6, fold t%6; 4 CPUs each, several per node
cell=$(sbatch --parsable -p "$PART" $dep --array=0-71 --cpus-per-task=4 --mem=24G --time=6:00:00 -J g1CELL \
       -o "$LOG/cell_%a.log" --wrap "$PY.group1 cell --month \$((SLURM_ARRAY_TASK_ID / 6 + 1)) --fold \$((SLURM_ARRAY_TASK_ID % 6))")
onl=$(sbatch --parsable -p "$PART" $dep --array=0-15 --cpus-per-task=4 --mem=24G --time=12:00:00 -J g1ONL \
      -o "$LOG/online_%a.log" --wrap "$PY.group1 online --chunk \$SLURM_ARRAY_TASK_ID --chunks 16")
sbatch -p "$PART" --dependency=afterok:"$cell":"$onl" --mem=32G --time=2:00:00 -J g1REP \
       -o "$LOG/report.log" --wrap "$PY.group1 report"
echo "cell methods $cell (72 jobs), online methods $onl (16 jobs); report after both -> $LOG/report.log"
