from functools import partial
import jax.numpy as jnp
import jax

from slimsac.utils.analysis_architectures import SimbaV1CriticAnalysisNet, SimbaV2CriticAnalysisNet, CriticAnalysisNet


class Analyzer:
    def __init__(self, p):
        if "simbav1" in p["algo_name"]:
            self.critic = SimbaV1CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
            self.remove_double_q = lambda params: params
        elif "simbav2" in p["algo_name"]:
            self.critic = SimbaV2CriticAnalysisNet(p["batch_norm"], p.get("n_bellman_iterations", 0) + 1)
            self.remove_double_q = lambda params: params
        else:
            self.critic = CriticAnalysisNet(p["features_qf"], p["layer_norm"], p["batch_norm"])
            self.remove_double_q = lambda params: jax.tree.map(lambda w: w[0], params)

        if "doubleq" in p["algo_name"] and "sdoubleq" not in p["algo_name"]:
            self.remove_double_q = lambda params: jax.tree.map(lambda w: w[0], params)

        self.apply_critic = jax.jit(self.critic.apply, static_argnames="use_running_average")

    @partial(jax.jit, static_argnames=("self", "filter_last_layer"))
    def analyze(self, params, grads, samples, filter_last_layer):
        params_single = filter_last_layer(self.remove_double_q(params))
        grads_single = filter_last_layer(self.remove_double_q(grads))
        params_norm, grads_norm, effective_lr = compute_norms(params_single, grads_single)

        # shape (batch_size, last_hidden_dim) | (n_layers, n_neurons)
        feature_matrix, score_neurons = self.apply_critic(
            params_single, samples.state, samples.action, use_running_average=True
        )

        return {
            "analysis/params_norm": params_norm,
            "analysis/grads_norm": grads_norm,
            "analysis/effective_lr": effective_lr,
            "analysis/srank": compute_srank(feature_matrix),
            "analysis/dead_neurons": compute_dead_neurons(score_neurons),
        }


def compute_norms(params_single, grads_single):
    # Ignore running statistics
    params_leaves = jax.tree.leaves(params_single["params"])
    grads_leaves = jax.tree.leaves(grads_single["params"])
    params_norm = 0
    grads_norm = 0
    effective_lr = 0
    total_params_count = 0

    for idx_w, w in enumerate(params_leaves):
        param_norm = jnp.linalg.norm(w)
        grad_norm = jnp.linalg.norm(grads_leaves[idx_w])
        params_norm += jnp.square(param_norm) * w.size
        grads_norm += jnp.square(grad_norm) * w.size
        effective_lr += w.size * grad_norm / (param_norm + 1e-9)
        total_params_count += w.size

    return (
        jnp.sqrt(params_norm / total_params_count),
        jnp.sqrt(grads_norm / total_params_count),
        effective_lr / total_params_count,
    )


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
