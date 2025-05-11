from __future__ import annotations
from typing import Any, Callable
import flax.linen as nn
import flax.core as fx
import jax
import jax.numpy as jnp
import optax

from slimsac.networks.architectures.batch_renorm import BatchRenorm

# Keys for RSNorm
_RUNNING_STATS_KEYS = ("rs_mean", "rs_var", "rs_count")


# Initializers
def orthogonal_init(scale: float = jnp.sqrt(2.0)):
    return nn.initializers.orthogonal(scale)


def he_normal_init():
    return nn.initializers.he_normal()


class ResidualBlock(nn.Module):
    hidden_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, inputs):
        x = nn.LayerNorm(dtype=self.dtype)(inputs)
        x = nn.Dense(self.hidden_dim * 4, kernel_init=he_normal_init(), dtype=self.dtype)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=he_normal_init(), dtype=self.dtype)(x)
        return inputs + x


class SimBaCriticNet(nn.Module):
    hidden_dim: int = 512
    num_blocks: int = 2
    eps: float = 1e-8
    n_heads: int = 1
    layer_norm: bool = False
    batch_norm: bool = False
    batch_norm_mode: str = "bn"
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, action: jnp.ndarray, use_running_average=False) -> jnp.ndarray:
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm
        else:
            raise NotImplementedError

        x = jnp.squeeze(x)

        mean = self.param("rs_mean", lambda _, s: jnp.zeros(s, x.dtype), (x.shape[-1],))
        var = self.param("rs_var", lambda _, s: jnp.ones(s, x.dtype), (x.shape[-1],))
        count = self.param("rs_count", lambda *_: jnp.array(0.0, dtype=self.dtype))

        normalized_x = (x - mean) / jnp.sqrt(var + self.eps)
        x = jnp.concatenate([normalized_x, action], -1)

        if self.batch_norm:
            x = BN(use_running_average=use_running_average)(x)

        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x)
        for _ in range(self.num_blocks):
            x = ResidualBlock(self.hidden_dim, dtype=self.dtype)(x)

        x = nn.LayerNorm(dtype=self.dtype)(x)

        if self.batch_norm:
            x = BN(use_running_average=use_running_average)(x)

        return nn.Dense(self.n_heads, kernel_init=orthogonal_init(1.0), dtype=self.dtype)(x)


def update_running_stats(params: fx.FrozenDict, batch_states: jnp.ndarray):
    """Update RSNorm using Welford's algorithm."""
    stats = params["params"]
    batch_states = jnp.squeeze(batch_states)
    mean, var, count = stats["rs_mean"], stats["rs_var"], stats["rs_count"]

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
    stats.update(
        {
            "rs_mean": new_mean,
            "rs_var": new_var,
            "rs_count": tot_count,
        }
    )
    
    params["params"] = stats
    return params


def copy_running_stats(from_params: fx.FrozenDict, to_params: fx.FrozenDict) -> fx.FrozenDict:
    updated = to_params.copy()
    for key in _RUNNING_STATS_KEYS:
        updated["params"][key] = from_params["params"][key]
    return updated


def _is_trainable(path, leaf):
    return not path or path[-1].key not in _RUNNING_STATS_KEYS


def build_simba_optimizer(
    params: fx.FrozenDict,
    learning_rate: float | Callable[[float], float],
    base_opt_fn: Callable = optax.adam,
) -> optax.GradientTransformation:
    mask = jax.tree_util.tree_map_with_path(_is_trainable, params, is_leaf=lambda x: isinstance(x, jax.Array))
    return optax.multi_transform(
        {
            True: base_opt_fn(learning_rate),
            False: optax.set_to_zero(),
        },
        mask,
    )
