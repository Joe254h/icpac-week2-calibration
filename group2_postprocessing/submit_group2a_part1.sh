#!/bin/bash
# Group 2a, part 1, on the full ICPAC mask, parallel partition:
#   2.1 MOS regression per cell (72 jobs, column files only) and
#   the one-pass statistics + row sample over the 315 GB table (12 jobs), then the checks.
#   GRAM_CPUS=96 bash ...   # fewer jobs per node (more nodes, more read bandwidth if it is per node)
set -euo pipefail
PART=${PART:-parallel}
export CALIB_TABLE=${CALIB_TABLE:-features_full}
GRAM_CPUS=${GRAM_CPUS:-48}   # 48 -> at most 4 jobs per node -> the 12 jobs spread over 3+ nodes
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXP=/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1
TAG=$([[ "$CALIB_TABLE" == *_full ]] && echo full || echo quarter)
LOG=$EXP/calibration/logs/group2a_$TAG
mkdir -p "$LOG"
PY="cd $REPO && python -u -m calib.group2a"
mos=$(sbatch --parsable -p "$PART" --array=0-71 --cpus-per-task=4 --mem=24G --time=6:00:00 -J g2MOS \
      -o "$LOG/mos_%a.log" --wrap "$PY mos --month \$((SLURM_ARRAY_TASK_ID / 6 + 1)) --fold \$((SLURM_ARRAY_TASK_ID % 6))")
sbatch -p "$PART" --dependency=afterok:"$mos" --mem=16G --time=1:00:00 -J g2MOSR -o "$LOG/mos_report.log" --wrap "$PY mos_report"
gr=$(sbatch --parsable -p "$PART" --array=1-12 --cpus-per-task="$GRAM_CPUS" --mem=64G --time=12:00:00 -J g2GRAM \
     -o "$LOG/gram_%a.log" --wrap "$PY gram --month \$SLURM_ARRAY_TASK_ID")
sbatch -p "$PART" --dependency=afterok:"$gr" --mem=8G --time=0:30:00 -J g2CHK -o "$LOG/gram_check.log" --wrap "$PY gram_check"
echo "2.1 MOS: $mos (72 jobs) -> $LOG/mos_report.log;  statistics pass: $gr (12 jobs) -> $LOG/gram_check.log"
