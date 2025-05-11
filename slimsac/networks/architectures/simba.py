from __future__ import annotations
import flax.linen as nn
import flax.core as fx
import jax
import jax.numpy as jnp

from slimsac.networks.architectures.batch_renorm import BatchRenorm


class ResidualBlock(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, inputs):
        x = nn.LayerNorm()(inputs)
        x = nn.Dense(self.hidden_dim * 4, kernel_init=nn.initializers.he_normal())(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
        return inputs + x


class SimBaCriticNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")

    @nn.compact
    def __call__(self, x: jnp.ndarray, action: jnp.ndarray, use_running_average=False) -> jnp.ndarray:
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm

        x = jnp.squeeze(x)

        mean = self.param("rs_mean", lambda _, s: jnp.zeros(s, x.dtype), (x.shape[-1],))
        var = self.param("rs_var", lambda _, s: jnp.ones(s, x.dtype), (x.shape[-1],))
        count = self.param("rs_count", lambda *_: jnp.array(0.0, dtype=jnp.float32))

        normalized_x = (x - jax.lax.stop_gradient(mean)) / jnp.sqrt(jax.lax.stop_gradient(var) + 1e-8)
        x = jnp.concatenate([normalized_x, action], -1)

        if self.batch_norm_mode in ["bn", "brn"]:
            x = BN(use_running_average=use_running_average)(x)

        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)
        for _ in range(self.num_blocks):
            x = ResidualBlock(self.hidden_dim)(x)

        x = nn.LayerNorm()(x)

        if self.batch_norm_mode in ["bn", "brn"]:
            x = BN(use_running_average=use_running_average)(x)

        return nn.Dense(self.n_heads, kernel_init=nn.initializers.orthogonal(1.0))(x)


def update_running_stats(params: fx.FrozenDict, batch_states: jnp.ndarray):
    """Update RSNorm using Welford's algorithm."""
    batch_states = jnp.squeeze(batch_states)
    mean, var, count = params["params"]["rs_mean"], params["params"]["rs_var"], params["params"]["rs_count"]

    # Compute batch mean and variance
    batch_mean = jnp.mean(batch_states, 0)
    batch_var = jnp.var(batch_states, 0)
    batch_count = batch_states.shape[0]  # batch size

    # Difference between batch mean and current running mean
    delta = batch_mean - mean
    tot_count = count + batch_count

    # Update running mean (incremental average)
    new_mean = mean + delta * batch_count / tot_count

    # Update running variance using Welford's algorithm
    m_a = var * count  # scaled existing variance
    m_b = batch_var * batch_count  # scaled new variance
    m2 = m_a + m_b + delta**2 * count * batch_count / tot_count  # combined second moment
    new_var = m2 / tot_count

    # Store updated stats
    params["params"].update({"rs_mean": new_mean, "rs_var": new_var, "rs_count": tot_count})
    return params
