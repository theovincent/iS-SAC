from functools import partial
import jax.numpy as jnp
import jax

from slimsac.utils.analysis_architectures import SimbaV1CriticAnalysisNet, SimbaV2CriticAnalysisNet, CriticAnalysisNet


class Analyzer:
    def __init__(self, p):
        if "simbav1" in p["algo_name"]:
            self.critic = SimbaV1CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
        elif "simbav2" in p["algo_name"]:
            self.critic = SimbaV2CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
        else:
            self.critic = CriticAnalysisNet(p["features_qf"], p["layer_norm"], p["batch_norm"])

        self.apply_critic = jax.jit(self.critic.apply, static_argnames="use_running_average")

    @partial(jax.jit, static_argnames="self")
    def analyze(self, params, grads, samples):
        # Ignore running statistics
        params_vector = params_to_vector(params["params"])
        grads_vector = params_to_vector(grads["params"])

        # shapre (batch_size, last_hidden_dim) | (n_layers, n_neurons)
        feature_matrix, score_neurons = self.apply_critic(
            params, samples.state, samples.action, use_running_average=True
        )

        return {
            "analysis/params_norm": jnp.linalg.norm(params_vector),
            "analysis/grads_norm": jnp.linalg.norm(grads_vector),
            "analysis/effective_lr": compute_effective_lr(params["params"]),
            "analysis/srank": compute_srank(feature_matrix),
            "analysis/dead_neurons": compute_dead_neurons(score_neurons),
        }


def params_to_vector(params):
    params_flatten = jax.tree.map(lambda w: w.flatten(), params)
    return jnp.concatenate(jax.tree.flatten(params_flatten)[0])


def compute_effective_lr(params):
    effective_lr_dict = jax.tree.map(lambda w: 1 / (jnp.linalg.norm(w) + 1e-8), params)
    return jnp.array(jax.tree.flatten(effective_lr_dict)[0]).mean()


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
