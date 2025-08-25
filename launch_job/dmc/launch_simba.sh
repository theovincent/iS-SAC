#!/bin/bash

ENVS="humanoid-stand humanoid-run dog-stand dog-run"

run_cmds() {
  algo="$1"
  seeds="$2"
  analysis="${3:-true}"
  k="${4:-}"

  script="launch_job/dmc/nhrfau/cluster_${algo}.sh"
  last=$((seeds/3))

  A=""
  [ "$analysis" = "true" ] && A="-a"

  BN=""; BN_prefix=""
  if [ "$algo" != "simbav1" ] && [ "$algo" != "simbav2" ]; then
    BN="-bn"
    BN_prefix="BN_"
  fi

  NBI=""; K_prefix=""
  if [ "$algo" = "issimbav1" ] || [ "$algo" = "issimbav2" ]; then
    [ -n "$k" ] || { echo "need -k for $algo"; exit 1; }
    NBI="-nbi $k"
    K_prefix="k${k}_"
  fi

  for env in $ENVS; do
    bash $script $A $BN $NBI -en V_${BN_prefix}${K_prefix}${env} --first_seed 1 --last_seed $last --n_parallel_seeds 3
  done
}

if [ $# -eq 0 ]; then
  for a in simbav1 simbav2 tfsimbav1 tfsimbav2; do
    run_cmds "$a" 6 true
  done
  for a in issimbav1 issimbav2; do
    for k in 1 5 10; do
      run_cmds "$a" 6 true "$k"
    done
  done
  exit 0
fi

ALGO="" ; K="" ; SEEDS="" ; ANALYSIS="true"

while [ $# -gt 0 ]; do
  case "$1" in
    -algo_name) ALGO="$2"; shift 2;;
    -k)         K="$2"; shift 2;;
    -seeds)     SEEDS="$2"; shift 2;;
    -analysis)  ANALYSIS="$2"; shift 2;;
    *) echo "unknown arg: $1"; exit 1;;
  esac
done

case "$ALGO" in
  simbav1|simbav2|tfsimbav1|tfsimbav2|issimbav1|issimbav2) ;;
  *) echo "bad -algo_name: $ALGO"; exit 1;;
esac

[ -n "$SEEDS" ] || { echo "need -seeds"; exit 1; }
if [ "$ALGO" = "issimbav1" ] || [ "$ALGO" = "issimbav2" ]; then
  [ -n "$K" ] || { echo "need -k for $ALGO"; exit 1; }
fi

run_cmds "$ALGO" "$SEEDS" "$ANALYSIS" "$K"
