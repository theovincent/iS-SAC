#!/bin/bash

source launch_job/parse_arguments.sh
parse_arguments $@

if ! tmux has-session -t sbx; then
    tmux new-session -d -s sbx
    echo "Created new tmux session - sbx"
fi

tmux send-keys -t sbx "cd $(pwd)" ENTER
tmux send-keys -t sbx "source env_gpu/bin/activate" ENTER
tmux send-keys -t sbx "export PYTHONPATH=$(pwd)" ENTER
FRACTION_GPU=$(echo "scale=2 ; 1 / ($LAST_SEED - $FIRST_SEED + 1)" | bc)
tmux send-keys -t sbx "export XLA_PYTHON_CLIENT_MEM_FRACTION=$FRACTION_GPU" ENTER

echo "launch train $ALGO_NAME local"
for (( seed=$FIRST_SEED; seed<=$LAST_SEED; seed++ ))
do
    tmux send-keys -t sbx\
    "python3 experiments/$ALGO_NAME.py --seed $seed $ARGS >> experiments/logs/$ENV_NAME/$EXPERIMENT_NAME/$ALGO_NAME/seed_$seed.out 2>&1 &" ENTER
done
tmux send-keys -t sbx "wait" ENTER
