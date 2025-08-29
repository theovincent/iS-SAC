#!/bin/bash

ENVS="humanoid-stand humanoid-run dog-stand dog-run"

run_cmds() {
  algo="$1"
  seeds="$2"
  analysis="${3:-true}"
  k="${4:-}"
  bn="${5:-false}"

  script="launch_job/dmc/nhrfau/cluster_${algo}.sh"
  last=$((seeds/3))

  A=""
  [ "$analysis" = "true" ] && A="-a"

  BN=""; BN_prefix=""
  if [ "$bn" = "true" ]; then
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
    bash "$script" $A $BN $NBI -en "V_${BN_prefix}${K_prefix}${env}" --first_seed 1 --last_seed "$last" --n_parallel_seeds 3
  done
}

ALGO="" ; K="" ; SEEDS="6" ; ANALYSIS="true" ; BN_ENABLED="false"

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
  simbav1|simbav2|tfsimbav1|tfsimbav2|issimbav1|issimbav2) ;;
  *) echo "bad -algo_name: $ALGO"; exit 1;;
esac

if [ "$ALGO" = "issimbav1" ] || [ "$ALGO" = "issimbav2" ]; then
  [ -n "$K" ] || { echo "need -k for $ALGO"; exit 1; }
fi

run_cmds "$ALGO" "$SEEDS" "$ANALYSIS" "$K" "$BN_ENABLED"
