#!/bin/bash

for ENV in humanoid-stand # humanoid-stand humanoid-run dog-stand dog-run
do
    launch_job/dmc/normal/cluster_simbav1.sh --experiment_name V_$ENV --first_seed 1 --last_seed 5 --n_parallel_seeds 2
    launch_job/dmc/normal/cluster_simbav1.sh --experiment_name V_BN_$ENV --first_seed 1 --last_seed 5 --n_parallel_seeds 2 --batch_norm
done