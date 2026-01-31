SHARED_PARAMS="--replay_buffer_capacity 1_000_000 --batch_size 256 --n_initial_samples 5_000 --update_horizon 1 \
--gamma 0.99 --horizon 1_000 --n_samples 500_000 --tau 0.005 --batch_norm --learning_rate_init 0.0001 --learning_rate_end 1e-5 \
--learning_rate_decay_steps 1_000_000"

launch_job/dmc/normal/local_metaissimbav2.sh --experiment_name BN_k9_first_act_humanoid-stand --n_bellman_iterations 9 --first_seed 1 --last_seed 2 $SHARED_PARAMS 