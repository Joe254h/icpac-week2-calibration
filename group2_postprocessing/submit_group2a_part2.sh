#!/bin/bash
# Group 2a part 2: linear models 2.2-2.6 and 2.12 fitted and scored from the one-pass sums.
# Needs part 1's statistics pass (gram_m01..12.npz). One job, minutes, parallel partition.
set -euo pipefail
PART=${PART:-parallel}
export CALIB_TABLE=${CALIB_TABLE:-features_full}
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXP=/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1
TAG=$([[ "$CALIB_TABLE" == *_full ]] && echo full || echo quarter)
LOG=$EXP/calibration/logs/group2a_$TAG
mkdir -p "$LOG"
dep=${1:+--dependency=afterok:$1}   # optional: the statistics-pass job id
sbatch -p "$PART" $dep --cpus-per-task=16 --mem=32G --time=2:00:00 -J g2LIN -o "$LOG/linear.log" \
  --wrap "cd $REPO && python -u -m calib.group2a_linear"
echo "linear models -> $LOG/linear.log"
