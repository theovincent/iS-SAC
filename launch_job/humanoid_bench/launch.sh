#!/bin/bash

ENVS=(
  "h1-walk"
  "h1-stand"
  "h1-run"
  "h1-reach"
  "h1-hurdle"
  "h1-crawl"
  "h1-maze"
  "h1-sit-simple"
  "h1-sit-hard"
  "h1-balance-simple"
  "h1-balance-hard"
  "h1-stair"
  "h1-slide"
  "h1-pole"
)
TOTAL_SEEDS=8
PARALLEL_SEEDS=4

run_cmds() {
  algo="$1"
  seeds="$2"
  analysis="${3:-true}"
  k="${4:-}"
  bn="${5:-false}"
  n_parallel="$6"

  script="launch_job/humanoid_bench/nhrfau/cluster_${algo}.sh"
  last=$((seeds / n_parallel))

  A=""
  [ "$analysis" = "true" ] && A=" -a"

  LR_ARG=""
  case "$algo" in
    sac|tfsac|issac) LR_ARG=" -lr 1e-3";;
  esac

  BN=""; BN_prefix=""
  if [ "$bn" = "true" ]; then
    BN=" -bn"
    BN_prefix="BN_"
  fi

  NBI=""; K_prefix=""
  if [ "$algo" = "issimbav1" ] || [ "$algo" = "issimbav2" ] || [ "$algo" = "issimbav2doubleq" ] || [ "$algo" = "issimbav2sdoubleq" ] || [ "$algo" = "issac" ]; then
    [ -n "$k" ] || { echo "need -k for $algo"; exit 1; }
    NBI=" -nbi $k"
    K_prefix="k${k}_"
  fi

  for env in "${ENVS[@]}"; do
    bash $script$A$LR_ARG$BN$NBI -en V_${BN_prefix}${K_prefix}${env} --first_seed 1 --last_seed 2 --n_parallel_seeds 4;
    bash $script$A$LR_ARG$BN$NBI -en V_${BN_prefix}${K_prefix}${env} --first_seed 5 --last_seed 5 --n_parallel_seeds 2;
  done
}

ALGO="" ; K="" ; SEEDS="$TOTAL_SEEDS" ; ANALYSIS="true" ; BN_ENABLED="false"

while [ $# -gt 0 ]; do
  case "$1" in
    -algo_name) ALGO="$2"; shift 2;;
    -k)         K="$2"; shift 2;;
    -seeds)     SEEDS="$2"; shift 2;;
    -analysis)  ANALYSIS="$2"; shift 2;;
    -bn)        BN_ENABLED="true"; shift 1;;
    *) echo "unknown arg: $1"; exit 1;;
  esac
done

case "$ALGO" in
  simbav1|simbav2|simbav2doubleq|tfsimbav2doubleq|issimbav2doubleq|issimbav2sdoubleq|tfsimbav1|tfsimbav2|issimbav1|issimbav2|sac|tfsac|issac) ;;
  *) echo "bad -algo_name: $ALGO"; exit 1;;
esac

if [ "$ALGO" = "issimbav1" ] || [ "$ALGO" = "issimbav2" ] || [ "$ALGO" = "issimbav2doubleq" ] || [ "$ALGO" = "issimbav2sdoubleq" ] || [ "$ALGO" = "issac" ]; then
  [ -n "$K" ] || { echo "need -k for $ALGO"; exit 1; }
fi

if (( SEEDS % PARALLEL_SEEDS != 0 )); then
  echo "bad args: seeds ($SEEDS) must be a multiple of PARALLEL_SEEDS ($PARALLEL_SEEDS)"
  exit 1
fi

run_cmds "$ALGO" "$SEEDS" "$ANALYSIS" "$K" "$BN_ENABLED" "$PARALLEL_SEEDS"