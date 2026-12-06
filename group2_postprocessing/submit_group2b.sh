#!/bin/bash
# Group 2b (methods 2.13-2.16): machine learning on the MBC residual, leave one year out.
# One command submits the whole chain on the parallel partition. Default: 48 CPUs per job and 4 jobs per
# node, so the 10 nodes (192 logical CPUs, ~232 GB each) are fully used:
#
#   1 linear   group 2a linear models refitted leave-one-year-out (benchmarks)     1 job
#   2 prepare  training cache (row sample, one .npy) + LOYO benchmark forecasts      1 job
#   3 bench    times every learner and estimates the fits                            1 job
#   4 tune     Optuna, 9 studies x WORKERS workers, all at once                      36 jobs
#              (trial 0 of each study = the default settings; for CatBoost the operational ones)
#   5 fit      9 studies x 17 held-out years, all at once (up to FIT_MAX running)    153 jobs
#   6 score    metrics on the sample's held-out rows                                 1 job
#   7 predict  every model on all 205,600 cells, one job per month                   12 jobs
#   8 report   metrics, bootstrap and maps on the full mask                          1 job
#
# Every step skips work that is already done, so re-running this script after a failure only
# redoes what is missing. Needs group 2a part 1 (gram + row sample) and the extracted columns.
#
# Settings (environment): PART, CPUS (per job, default 48), MEM (per job, default 52G), WORKERS (Optuna
# workers per study, default 4), G2B_TRIALS (trial cap per study, shared by its workers, default 80),
# G2B_TUNE_SECONDS (tuning time limit per worker, default 8 h), FIT_MAX (fits running at once,
# default 40), FIT_TIME, PRED_TIME, AFTER (a job id: skip steps 1-2 and start after that job, e.g. a
# prepare job that is already queued or running).
set -euo pipefail
PART=${PART:-parallel}
CPUS=${CPUS:-48}
MEM=${MEM:-52G}
WORKERS=${WORKERS:-4}
export CALIB_TABLE=${CALIB_TABLE:-features_full}
export G2B_TRIALS=${G2B_TRIALS:-80}
export G2B_TUNE_SECONDS=${G2B_TUNE_SECONDS:-28800}
FIT_MAX=${FIT_MAX:-40}
FIT_TIME=${FIT_TIME:-12:00:00}
PRED_TIME=${PRED_TIME:-12:00:00}
TUNE_TIME=$(( G2B_TUNE_SECONDS / 3600 + 3 )):00:00
# the partition's time limit: every job asks for at most that (a longer request would be refused
# halfway through submitting the chain)
to_sec() {  # D-HH:MM:SS | HH:MM:SS | MM:SS | infinite -> seconds
  local t=$1 d=0
  [[ $t == infinite || $t == UNLIMITED ]] && { echo 999999999; return; }
  [[ $t == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
  IFS=: read -r a b c <<<"$t"
  if [[ -z $c ]]; then echo $(( d*86400 + 10#$a*60 + 10#${b:-0} )); else echo $(( d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c )); fi
}
MAXT=$(sinfo -h -p "$PART" -o %l 2>/dev/null | head -1)
MAXS=$(to_sec "${MAXT:-infinite}")
clamp() { local s; s=$(to_sec "$1"); (( s > MAXS )) && s=$MAXS; printf '%d:%02d:00' $(( s / 3600 )) $(( s % 3600 / 60 )); }
echo "partition $PART time limit: ${MAXT:-unknown}"
TUNE_TIME=$(clamp "$TUNE_TIME"); FIT_TIME=$(clamp "$FIT_TIME"); PRED_TIME=$(clamp "$PRED_TIME")
T2=$(clamp 2:00:00); T3=$(clamp 3:00:00)
if (( $(to_sec "$TUNE_TIME") < G2B_TUNE_SECONDS + 1800 )); then
  export G2B_TUNE_SECONDS=$(( $(to_sec "$TUNE_TIME") - 1800 ))
  echo "tuning time limit lowered to $G2B_TUNE_SECONDS s to fit the partition"
fi
REPO=$(cd "$(dirname "$0")/.." && pwd)
EXP=/scratch/njoel/s2s_master_data/experiments/ICPAC_WEEK2_DRIVERS_245_V1
TAG=$([[ "$CALIB_TABLE" == *_full ]] && echo full || echo quarter)
LOG=$EXP/calibration/logs/group2b_$TAG
mkdir -p "$LOG"
STUDIES=(catboost_A catboost_B lightgbm_A lightgbm_B xgboost_A xgboost_B rf_B svr_B mlp_B)
NS=${#STUDIES[@]}
LIST="${STUDIES[*]}"
# The Python the jobs run: the one this script is started from (activate climate_dell first).
# Batch jobs do not activate conda themselves, so the full path is written into every job, and
# the packages every step needs are checked here, before anything is submitted.
PY=${PY:-$(command -v python)}
if ! "$PY" -c "import numpy, sklearn, optuna, catboost, lightgbm, xgboost" 2>/dev/null; then
  echo "$PY lacks a package the study needs:"
  "$PY" -c "import numpy, sklearn, optuna, catboost, lightgbm, xgboost" 2>&1 | tail -1
  echo "Activate the environment (conda activate climate_dell) or install it:"
  echo "  pip install optuna==4.9.0 catboost lightgbm xgboost scikit-learn"
  exit 1
fi
echo "python: $PY"
RUN="cd $REPO && export PYTHONWARNINGS=ignore && $PY -u -m calib.group2b"
sb() { sbatch --parsable -p "$PART" "$@"; }

LINEAR_DONE=$EXP/calibration/group2a_$TAG/linear_loyo/LINEAR_COEFS.npz
if [[ -n ${AFTER:-} ]]; then
  j1=skipped; j2=$AFTER
elif [[ -f $LINEAR_DONE ]]; then  # the linear models are already refitted: prepare at once
  j1=done
  j2=$(sb --cpus-per-task=8 --mem=48G --time=$T3 -J g2bPREP -o "$LOG/2_prepare.log" \
    --wrap "$RUN prepare")
else
  j1=$(sb --cpus-per-task=16 --mem=32G --time=$T2 -J g2bLIN -o "$LOG/1_linear_loyo.log" \
    --wrap "cd $REPO && $PY -u -m calib.group2a_linear --scheme loyo")
  j2=$(sb -d afterok:$j1 --cpus-per-task=8 --mem=48G --time=$T3 -J g2bPREP -o "$LOG/2_prepare.log" \
    --wrap "$RUN prepare")
fi
j3=$(sb -d afterok:$j2 --cpus-per-task=$CPUS --mem=$MEM --time=$T3 -J g2bBENCH -o "$LOG/3_bench.log" \
  --wrap "$RUN bench")
j4=$(sb -d afterok:$j2 --array=0-$(( NS * WORKERS - 1 )) --cpus-per-task=$CPUS --mem=$MEM --time=$TUNE_TIME \
  -J g2bTUNE -o "$LOG/4_tune_%a.log" \
  --wrap "set -- $LIST; shift \$((SLURM_ARRAY_TASK_ID / $WORKERS)); $RUN tune --study \$1")
# fits start when tuning has ended (afterany); a study with no finished trial is NOT fitted with
# defaults unless G2B_ALLOW_DEFAULT=1 (the fit stops with that message)
j5=$(sb -d afterany:$j4 --array=0-$(( NS * 17 - 1 ))%$FIT_MAX --cpus-per-task=$CPUS --mem=$MEM --time=$FIT_TIME \
  -J g2bFIT -o "$LOG/5_fit_%a.log" \
  --wrap "set -- $LIST; shift \$((SLURM_ARRAY_TASK_ID / 17)); $RUN fit --study \$1 --year \$((2005 + SLURM_ARRAY_TASK_ID % 17))")
j6=$(sb -d afterany:$j5 --cpus-per-task=8 --mem=48G --time=$T2 -J g2bSCORE -o "$LOG/6_score.log" \
  --wrap "$RUN score")
j7=$(sb -d afterany:$j5 --array=1-12 --cpus-per-task=$CPUS --mem=64G --time=$PRED_TIME -J g2bPRED \
  -o "$LOG/7_predict_m%a.log" --wrap "$RUN predict --month \$SLURM_ARRAY_TASK_ID")
# afterany: report_full stops with the names of any missing months; rerun this script to redo
# only those (every step skips finished work), then the report runs again
j8=$(sb -d afterany:$j7 --cpus-per-task=8 --mem=32G --time=$T2 -J g2bREPORT -o "$LOG/8_report_full.log" \
  --wrap "$RUN report_full")

echo "submitted on $PART: linear $j1, prepare $j2, bench $j3, tune $j4 (${NS}x${WORKERS}), fit $j5 (${NS}x17),"
echo "  score $j6, predict $j7 (12 months), report $j8"
echo "logs: $LOG"
echo "watch: squeue -u \$USER;  tail -f $LOG/3_bench.log;  grep -h 'trial\\|PASS' $LOG/4_tune_*.log | tail"
