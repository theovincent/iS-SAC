import argparse
from functools import wraps
from typing import Callable, List


def output_added_arguments(add_algo_arguments: Callable) -> Callable:
    @wraps(add_algo_arguments)
    def decorated(parser: argparse.ArgumentParser) -> List[str]:
        unfiltered_old_arguments = list(parser._option_string_actions.keys())

        add_algo_arguments(parser)

        unfiltered_arguments = list(parser._option_string_actions.keys())
        unfiltered_added_arguments = [
            argument for argument in unfiltered_arguments if argument not in unfiltered_old_arguments
        ]

        return [
            argument.strip("-")
            for argument in unfiltered_added_arguments
            if argument.startswith("--") and argument not in ["--help"]
        ]

    return decorated


@output_added_arguments
def add_base_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-en",
        "--experiment_name",
        help="Experiment name.",
        type=str,
        required=True,
    )
    parser.add_argument(
        "-s",
        "--seed",
        help="Seed of the experiment.",
        type=int,
        required=True,
    )
    parser.add_argument(
        "-dw",
        "--disable_wandb",
        help="Disable wandb.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "-rbc",
        "--replay_buffer_capacity",
        help="Replay Buffer capacity.",
        type=int,
        default=1_000_000,
    )
    parser.add_argument(
        "-bs",
        "--batch_size",
        help="Batch size for training.",
        type=int,
        default=256,
    )
    parser.add_argument(
        "-ls",
        "--learning_starts",
        help="How many samples to collect before training starts.",
        type=int,
        default=5000,
    )
    parser.add_argument(
        "-uh",
        "--update_horizon",
        help="Value of n in n-step TD update.",
        type=int,
        default=1,
    )
    parser.add_argument(
        "-gamma",
        "--gamma",
        help="Discounting factor.",
        type=float,
        default=0.99,
    )
    parser.add_argument(
        "-lr",
        "--learning_rate",
        help="Learning rate.",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "-horizon",
        "--horizon",
        help="Horizon for truncation.",
        type=int,
        default=1_000,
    )
    parser.add_argument(
        "-n",
        "--n_samples",
        type=int,
        help="number of collected samples.",
        default=1_000_000,
    )
    parser.add_argument(
        "-utd",
        "--data_to_update",
        help="Number of data points to collect per online Q-network update.",
        type=float,
        default=1,
    )
    parser.add_argument(
        "-fq",
        "--features_qf",
        type=int,
        nargs="*",
        help="List of features for the Q-networks.",
        default=[256, 256],
    )
    parser.add_argument(
        "-fpi",
        "--features_pi",
        type=int,
        nargs="*",
        help="List of features for the actor.",
        default=[256, 256],
    )


def add_tau(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-tau",
        "--tau",
        help="Tau in target update.",
        type=float,
        default=5e-3,
    )


def add_layer_norm(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-ln",
        "--layer_norm",
        help="Flag to add layer norm for each layer.",
        default=False,
        action="store_true",
    )


def add_batch_norm(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-bnm",
        "--batch_norm_mode",
        help="Batch normalization mode.",
        type=str,
        default="no",
        choices=["no", "bn", "brn"],
    )


def add_n_bellman_iterations(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-nbi",
        "--n_bellman_iterations",
        help="Number of bellman iterations to train in parallel. (K)",
        type=int,
        default=3,
    )
    parser.add_argument(
        "-otu",
        "--one_target_update",
        help="Flag to enable only one target getting updated.",
        default=False,
        action="store_true",
    )
    parser.add_argument(
        "-aa",
        "--actor_aggregation",
        help="How the loss for the actor update is determined.",
        type=str,
        default="random",
        choices=["random", "mean", "min", "max", "gamma", "sum"],
    )
    parser.add_argument(
        "-ca",
        "--critic_aggregation",
        help="How the loss for the critic update is determined.",
        type=str,
        default="mean",
        choices=["mean", "min", "max", "gamma", "sum"],
    )
    parser.add_argument(
        "-lw",
        "--loss_weights",
        type=float,
        nargs="*",
        help="List of weights for actor and critic loss.",
        default=None,
    )


def add_simba_parameters(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-snb",
        "--simba_num_blocks",
        help="Number of blocks in the SimBa critic network. If 0 then use classical MLP.",
        type=int,
        default=2,
    )


@output_added_arguments
def add_sac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)


@output_added_arguments
def add_distsac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)


@output_added_arguments
def add_tfsac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)


@output_added_arguments
def add_disttfsac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)


@output_added_arguments
def add_issac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)
    add_n_bellman_iterations(parser)


@output_added_arguments
def add_distissac_arguments(parser: argparse.ArgumentParser):
    add_tau(parser)
    add_layer_norm(parser)
    add_batch_norm(parser)
    add_simba_parameters(parser)
    add_n_bellman_iterations(parser)
