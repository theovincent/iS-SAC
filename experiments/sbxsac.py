import os
import sys
import time

import gymnasium as gym
import wandb
from wandb.integration.sb3 import WandbCallback

from experiments.parser import parse
from sbx.sac.sbxsac import SBXSAC
from sbx.common.callbacks import EvalCallback


def run(argvs=sys.argv[1:]):
    args = parse(argvs)
    experiment_time = time.time()

    with wandb.init(
        project="GI-SAC",
        entity="sairol",
        name=str(args["seed"]),
        group=args["group_name"],
        tags=[],
        sync_tensorboard=True,
        config=args,
        mode="online" if not args["disable_wandb"] else "disabled",
        settings=wandb.Settings(_disable_stats=True),
    ) as wandb_run:
        model = SBXSAC(
            ("MlpPolicy"),
            gym.make(args["env"]),
            learning_rate=0.001,
            learning_starts=5000,
            tensorboard_log=f"logs/{args['experiment_name']}_{args['env']}/seed_{args['seed']}/time={experiment_time}/",
            policy_kwargs={
                "net_arch": {"pi": [256, 256], "qf": args["net_arch_qf"]},
                "n_critics": args["n_critics"],
            },
            seed=args["seed"],
        )

        # Create log dir where evaluation results will be saved
        eval_log_dir = (
            f"./eval_logs/{args['experiment_name']}_{args['env']}/seed_{args['seed']}/time={experiment_time}/eval/"
        )
        os.makedirs(eval_log_dir, exist_ok=True)

        # Create callback that evaluates agent
        eval_callback = EvalCallback(
            gym.make(args["env"]),
            jax_random_key_for_seeds=args["seed"],
            best_model_save_path=None,
            log_path=eval_log_dir,
            n_eval_episodes=1,
            deterministic=True,
            render=False,
        )
        callback_list = [eval_callback, WandbCallback(verbose=0)]

        model.learn(total_timesteps=args["n_samples"], progress_bar=True, callback=callback_list)


if __name__ == "__main__":
    run()
