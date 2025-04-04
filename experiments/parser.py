import argparse
from math import comb
from typing import Dict, List, Union


def parse(argvs: List[str]) -> Dict[str, Union[str, int, float]]:
    parser = argparse.ArgumentParser("Arguments for the GI-SAC library.")

    # base/sac args
    parser.add_argument(
        "-en",
        "--experiment_name",
        help="Experiment name.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-e",
        "--env",
        type=str,
        required=True,
        help="environment name.",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        required=True,
        help="seed.",
    )
    parser.add_argument(
        "-dw",
        "--disable_wandb",
        help="Disable wandb.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "-n",
        "--n_samples",
        type=int,
        help="number of collected samples.",
        default=1_000_000,
    )
    parser.add_argument(
        "-naq",
        "--net_arch_qf",
        type=int,
        nargs="*",
        help="architecture of the critics.",
        default=[256, 256],
    )
    parser.add_argument(
        "-nc",
        "--n_critics",
        help="Number of critics trained in parallel.",
        type=int,
        default=2,
    )
    args, remaining_argvs = parser.parse_known_args(argvs)
    args = vars(args)
    args["group_name"] = args["experiment_name"]
    return args