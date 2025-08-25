from functools import partial
import jax.numpy as jnp
import jax
from flax.traverse_util import flatten_dict

from slimsac.utils.analysis_architectures import SimbaV1CriticAnalysisNet, SimbaV2CriticAnalysisNet, CriticAnalysisNet


class Analysis:
    def __init__(self, p):
        if "simbav1" in p["algo_name"]:
            self.critic = SimbaV1CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
        elif "simbav2" in p["algo_name"]:
            self.critic = SimbaV2CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
        else:
            self.critic = CriticAnalysisNet(p["features_qf"], p["layer_norm"], p["batch_norm"])

        self.apply_critic = jax.jit(self.critic.apply)

    @partial(jax.jit, static_argnames="self")
    def compute_metrics(self, params, grads, samples):
        # Ignore running statistics
        params_vector = params_to_vector(params["params"])
        grads_vector = params_to_vector(grads["params"])

        # shapre (batch_size, last_hidden_dim) | (n_layers, n_neurons)
        feature_matrix, score_neurons = self.apply_critic(params, samples.state, samples.action)

        logs = {
            "analysis/params_norm": jnp.linalg.norm(params_vector),
            "analysis/grads_norm": jnp.linalg.norm(grads_vector),
            "analysis/effective_lr": compute_effective_lr(critic_params["params"], critic_grads["params"]),
            "analysis/srank": compute_srank(feature_matrix),
            "analysis/dead_neurons": compute_dead_neurons(score_neurons),
        }

        return logs


def params_to_vector(params):
    params_flatten = jax.tree.map(lambda w: w.flatten(), flatten_dict(params["params"]))
    return jnp.concatenate(list(params_flatten.values()))


def compute_effective_lr(params, grads, prefix=""):
    flat_params = flatten_dict(params, sep="/")
    flat_grads = flatten_dict(grads, sep="/")
    keys = flat_params.keys() & flat_grads.keys()
    return {
        f"{prefix}effective_lr/{k}": (jnp.linalg.norm(flat_grads[k]) / (jnp.linalg.norm(flat_params[k]) + 1e-8)).item()
        for k in keys
    }


def compute_srank(feature_matrix, delta=0.01):
    singular_vals = jnp.linalg.svd(feature_matrix, full_matrices=False, compute_uv=False)
    sorted_singular_vals = jnp.sort(singular_vals, descending=True)
    singular_vals_cumsum = jnp.cumsum(sorted_singular_vals)
    return jnp.searchsorted(singular_vals_cumsum, (1 - delta) * singular_vals_cumsum[-1], side="left") + 1


def compute_dead_neurons(score_neurons, tau=0.0):
    dead_neurons = 0
    total_neurons = 0
    for score in score_neurons:
        dead_neurons += jnp.count_nonzero(score / (score.mean() + 1e-9) <= tau).sum()
        total_neurons += score.size
    return dead_neurons / total_neurons
