import numpy as np
import jax.numpy as jnp
from flax.traverse_util import flatten_dict

from slimsac.sample_collection.replay_buffer import ReplayBuffer
from slimsac.utils.analysis_architectures import SimbaV1CriticAnalysisNet, SimbaV2CriticAnalysisNet, CriticAnalysisNet


def compute_srank(feature_matrix, delta=0.01):
    singular_vals = np.linalg.svd(feature_matrix, full_matrices=False, compute_uv=False)
    sorted_singular_vals = np.sort(singular_vals)[::-1]
    singular_vals_cumsum = np.cumsum(sorted_singular_vals)
    return np.searchsorted(singular_vals_cumsum, (1 - delta) * singular_vals_cumsum[-1], side="left") + 1


def compute_dead_neurons(score_neurons, tau=0):
    dead_neurons = 0
    total_neurons = 0
    for score in score_neurons:
        dead_neurons += np.count_nonzero(score / (score.mean() + 1e-9) <= tau)
        total_neurons += score.size
    return dead_neurons / total_neurons


def compute_gradient_norm(grads, prefix="analysis/"):
    flat = flatten_dict(grads, sep="/")
    return {f"{prefix}gradient_norm/{k}": jnp.linalg.norm(v).item() for k, v in flat.items()}


def compute_parameter_norm(params, prefix="analysis/"):
    flat = flatten_dict(params, sep="/")
    return {f"{prefix}parameter_norm/{k}": jnp.linalg.norm(v).item() for k, v in flat.items()}


def compute_effective_lr(params, grads, prefix="analysis/"):
    flat_params = flatten_dict(params, sep="/")
    flat_grads = flatten_dict(grads, sep="/")
    keys = flat_params.keys() & flat_grads.keys()
    return {
        f"{prefix}effective_lr/{k}": (jnp.linalg.norm(flat_grads[k]) / (jnp.linalg.norm(flat_params[k]) + 1e-8)).item()
        for k in keys
    }


def add_analysis(critic_params, critic_grads, rb: ReplayBuffer, p):
    if "simbav1" in p["algo_name"]:
        critic = SimbaV1CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
    elif "simbav2" in p["algo_name"]:
        critic = SimbaV2CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
    else:
        critic = CriticAnalysisNet(p["features_qf"], p["layer_norm"], p["batch_norm"])

    samples = rb.sample(size=2048)  # Typically 2048 used for srank
    (feature_matrix, score_neurons), _ = critic.apply(
        critic_params, samples.state, samples.action, mutable=["batch_stats"]
    )

    logs = {
        "analysis/srank": float(compute_srank(feature_matrix)),
        "analysis/dead_neurons": float(compute_dead_neurons(score_neurons)),
    }
    logs.update(compute_gradient_norm(critic_grads["params"]))
    logs.update(compute_parameter_norm(critic_params["params"]))
    logs.update(compute_effective_lr(critic_params["params"], critic_grads["params"]))

    return logs
