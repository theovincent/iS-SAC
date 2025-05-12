SHARED_ARGS="--features 512 --replay_buffer_capacity 1_000_000 --batch_size 256 --update_horizon 1 --gamma 0.99 \
    --learning_rate 1e-3 --horizon 1_000 --n_samples 500_000 --data_to_update 4 --features_qf 512 --features_pi 256 256 \
    --tau 5e-3"

GAME="dog-run" # humanoid-stand humanoid-walk humanoid-run dog-stand dog-walk dog-run dog-trot
N_BELLMAN_ITERATIONS=4
LAYER_NORM=1  # 0 1
BATCH_NORM_MODE="bn"  # bn brn
SIMBA_NUM_BLOCKS=2 # 0 2

PLATFORM="normal/local"  # nhrfau/cluster normal/cluster normal/local

if [ $PLATFORM == "normal/local" ]
then
    SHARED_ARGS="$SHARED_ARGS --tmux_name slimsac"
fi
if [ $LAYER_NORM == 1 ]
then
    SHARED_ARGS="$SHARED_ARGS --layer_norm"
fi

SHARED_ARGS="$SHARED_ARGS --batch_norm_mode $BATCH_NORM_MODE --simba_num_blocks $SIMBA_NUM_BLOCKS"
SHARED_NAME="LN${LAYER_NORM}_BNM${BATCH_NORM_MODE}_SNB${SIMBA_NUM_BLOCKS}"
# ----- L2 Loss -----
SAC_ARGS="--experiment_name L2_${SHARED_NAME}_${GAME}"
launch_job/dmc/${PLATFORM}_sac.sh --first_seed 1 --last_seed 2 --n_parallel_seeds 1 $SHARED_ARGS $SAC_ARGS
launch_job/dmc/${PLATFORM}_tfsac.sh --first_seed 1 --last_seed 2 --n_parallel_seeds 1 $SHARED_ARGS $SAC_ARGS

ISSAC_ARGS="--experiment_name L2_K${N_BELLMAN_ITERATIONS}_${SHARED_NAME}_${GAME} --n_bellman_iterations $N_BELLMAN_ITERATIONS"
launch_job/dmc/${PLATFORM}_issac.sh --first_seed 1 --last_seed 2 --n_parallel_seeds 1 $SHARED_ARGS $L2_ARGS $ISSAC_ARGS
