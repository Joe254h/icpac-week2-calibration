#!/bin/bash
# Group 2b (methods 2.13-2.16): machine learning on the MBC residual, leave one year out.
# One command submits the whole chain on the parallel partition, 32 CPUs per job:
#
#   1 linear   group 2a linear models refitted leave-one-year-out (benchmarks)     1 job
#   2 prepare  training cache (row sample, one .npy) + LOYO benchmark forecasts      1 job
#   3 bench    times every learner and estimates the fits                            1 job
#   4 tune     Optuna, 9 studies x WORKERS workers, all at once                      18 jobs
#   5 fit      9 studies x 17 held-out years, all at once (up to FIT_MAX running)    153 jobs
#   6 score    metrics on the sample's held-out rows                                 1 job
#   7 predict  every model on all 205,600 cells, one job per month                   12 jobs
#   8 report   metrics, bootstrap and maps on the full mask                          1 job
#
# Every step skips work that is already done, so re-running this script after a failure only
# redoes what is missing. Needs group 2a part 1 (gram + row sample) and the extracted columns.
#
# Settings (environment): PART, WORKERS (Optuna workers per study, default 2), G2B_TRIALS (trial cap
# per study, default 40), G2B_TUNE_SECONDS (tuning time limit per worker, default 8 h), FIT_MAX,
# FIT_TIME, PRED_TIME.
set -euo pipefail
PART=${PART:-parallel}
CPUS=32
WORKERS=${WORKERS:-2}
export CALIB_TABLE=${CALIB_TABLE:-features_full}
export G2B_TRIALS=${G2B_TRIALS:-40}
export G2B_TUNE_SECONDS=${G2B_TUNE_SECONDS:-28800}
FIT_MAX=${FIT_MAX:-40}
FIT_TIME=${FIT_TIME:-12:00:00}
PRED_TIME=${PRED_TIME:-12:00:00}
TUNE_TIME=$(( G2B_TUNE_SECONDS / 3600 + 3 )):00:00
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXP=/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1
TAG=$([[ "$CALIB_TABLE" == *_full ]] && echo full || echo quarter)
LOG=$EXP/calibration/logs/group2b_$TAG
mkdir -p "$LOG"
STUDIES=(catboost_A catboost_B lightgbm_A lightgbm_B xgboost_A xgboost_B rf_B svr_B mlp_B)
NS=${#STUDIES[@]}
LIST="${STUDIES[*]}"
RUN="cd $REPO && export PYTHONWARNINGS=ignore && python -u -m calib.group2b"
sb() { sbatch --parsable -p "$PART" "$@"; }

j1=$(sb --cpus-per-task=16 --mem=32G --time=2:00:00 -J g2bLIN -o "$LOG/1_linear_loyo.log" \
  --wrap "cd $REPO && python -u -m calib.group2a_linear --scheme loyo")
j2=$(sb -d afterok:$j1 --cpus-per-task=8 --mem=48G --time=3:00:00 -J g2bPREP -o "$LOG/2_prepare.log" \
  --wrap "$RUN prepare")
j3=$(sb -d afterok:$j2 --cpus-per-task=$CPUS --mem=48G --time=3:00:00 -J g2bBENCH -o "$LOG/3_bench.log" \
  --wrap "$RUN bench")
j4=$(sb -d afterok:$j2 --array=0-$(( NS * WORKERS - 1 )) --cpus-per-task=$CPUS --mem=48G --time=$TUNE_TIME \
  -J g2bTUNE -o "$LOG/4_tune_%a.log" \
  --wrap "set -- $LIST; shift \$((SLURM_ARRAY_TASK_ID / $WORKERS)); $RUN tune --study \$1")
# fits start when tuning has ended (afterany: a failed study falls back to default settings,
# and the score and report print which settings every study used)
j5=$(sb -d afterany:$j4 --array=0-$(( NS * 17 - 1 ))%$FIT_MAX --cpus-per-task=$CPUS --mem=48G --time=$FIT_TIME \
  -J g2bFIT -o "$LOG/5_fit_%a.log" \
  --wrap "set -- $LIST; shift \$((SLURM_ARRAY_TASK_ID / 17)); $RUN fit --study \$1 --year \$((2005 + SLURM_ARRAY_TASK_ID % 17))")
j6=$(sb -d afterany:$j5 --cpus-per-task=8 --mem=48G --time=2:00:00 -J g2bSCORE -o "$LOG/6_score.log" \
  --wrap "$RUN score")
j7=$(sb -d afterany:$j5 --array=1-12 --cpus-per-task=$CPUS --mem=64G --time=$PRED_TIME -J g2bPRED \
  -o "$LOG/7_predict_m%a.log" --wrap "$RUN predict --month \$SLURM_ARRAY_TASK_ID")
# afterany: report_full stops with the names of any missing months; rerun this script to redo
# only those (every step skips finished work), then the report runs again
j8=$(sb -d afterany:$j7 --cpus-per-task=8 --mem=32G --time=2:00:00 -J g2bREPORT -o "$LOG/8_report_full.log" \
  --wrap "$RUN report_full")

echo "submitted on $PART: linear $j1, prepare $j2, bench $j3, tune $j4 (${NS}x${WORKERS}), fit $j5 (${NS}x17),"
echo "  score $j6, predict $j7 (12 months), report $j8"
echo "logs: $LOG"
echo "watch: squeue -u \$USER;  tail -f $LOG/3_bench.log;  grep -h 'trial\\|PASS' $LOG/4_tune_*.log | tail"
