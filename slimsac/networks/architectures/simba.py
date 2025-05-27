from __future__ import annotations

import functools
from typing import Tuple, Dict, Any, Optional, Sequence

import flax.linen as nn
import jax.numpy as jnp
import jax

from slimsac.networks.architectures.batch_renorm import BatchRenorm
from slimsac.networks.architectures.simba_utils import (
    PreLNResidualBlock,
    LinearCritic,
    HyperEmbedder,
    HyperLERPBlock,
    HyperCategoricalValue,
    tree_map_until_match,
    l2normalize_layer, NormalTanhPolicy,
)


def normalize_obs(x, obs_norm):
    obs_mean, obs_var = obs_norm()
    return (x - obs_mean) / jnp.sqrt(obs_var + 1e-8)


def normalize_rewards(rewards, r_norm, current_return_max, normalized_g_max):
    _, r_var = r_norm()
    var_denominator = jnp.sqrt(r_var + 1e-8)
    min_required_denominator = current_return_max / normalized_g_max
    denominator = jnp.maximum(var_denominator, min_required_denominator)
    return rewards / denominator


def update_mutable_params(params, mutable_stats):
    return {k: mutable_stats[k] if k in mutable_stats else v for k, v in params.items()}


class SimbaCriticNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    observation_dim: int

    def setup(self):
        # taken from SimBaV2
        self.embedder = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))
        self.encoder = nn.Sequential(
            [
                *[PreLNResidualBlock(hidden_dim=self.hidden_dim) for _ in range(self.num_blocks)],
                nn.LayerNorm(),
            ]
        )
        self.predictor = nn.vmap(
            LinearCritic,
            variable_axes={"params": -1},
            split_rngs={"params": True},
            in_axes=None,
            out_axes=-1,
            axis_size=self.n_heads,
        )()

        # own additions
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm
        else:
            BN = lambda: lambda x, **kwargs: x

        self.batch_norm_1 = BN()
        self.batch_norm_2 = BN()
        self.batch_norm_3 = BN()
        self.obs_norm = RSNorm(self.observation_dim)

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm)
        x = jnp.concatenate((x, actions), axis=-1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x = self.encoder(x)
        x = self.batch_norm_3(x, use_running_average=use_running_average)
        x, info = self.predictor(x)
        return x, info

    def after_critic_update(self, critic_params):
        return critic_params

    def update_rolling_stats(self, obs, current_return):
        self.obs_norm(obs, update_stats=True)

class SimbaActorNet(nn.Module):
    hidden_dim: int
    num_blocks: int
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2

    def setup(self):
        self.embedder = nn.Dense(
            self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0)
        )
        self.encoder = nn.Sequential(
            [
                *[PreLNResidualBlock(hidden_dim=self.hidden_dim)
                  for _ in range(self.num_blocks)],
                nn.LayerNorm(),
            ]
        )
        self.predictor = NormalTanhPolicy(self.action_dim)

    @nn.compact
    def __call__(self, observations: jnp.ndarray, noise_key=None) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.squeeze(observations)
        y = self.embedder(x)
        z = self.encoder(y)
        dist, info = self.predictor(z, temperature=0.0 if noise_key is None else 1.0)

        if noise_key is None:
            noise_key = jax.random.PRNGKey(0)
        actions = dist.sample(seed=noise_key)
        log_probs = dist.log_prob(actions)

        return actions, log_probs

class SimbaV2Critic(nn.Module):
    hidden_dim: int
    num_blocks: int
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")
    observation_dim: int
    c_shift: float = 3.0
    num_bins: int = 101
    normalized_g_max: float = 5.0

    def setup(self):
        # taken from SimBaV2
        scaler_init = jnp.sqrt(2 / self.hidden_dim)
        scaler_scale = jnp.sqrt(2 / self.hidden_dim)
        alpha_init = 1 / (self.num_blocks + 1)
        alpha_scale = 1 / jnp.sqrt(self.hidden_dim)

        self.embedder = HyperEmbedder(
            hidden_dim=self.hidden_dim,
            scaler_init=scaler_init,
            scaler_scale=scaler_scale,
            c_shift=self.c_shift,
        )
        self.encoder = nn.Sequential(
            [
                HyperLERPBlock(
                    hidden_dim=self.hidden_dim,
                    scaler_init=scaler_init,
                    scaler_scale=scaler_scale,
                    alpha_init=alpha_init,
                    alpha_scale=alpha_scale,
                )
                for _ in range(self.num_blocks)
            ]
        )

        self.predictor = nn.vmap(
            functools.partial(
                HyperCategoricalValue,
                hidden_dim=self.hidden_dim,
                num_bins=self.num_bins,
                min_v=-self.normalized_g_max,
                max_v=self.normalized_g_max,
                scaler_init=1.0,
                scaler_scale=1.0,
            ),
            variable_axes={"params": -1},
            split_rngs={"params": True},
            in_axes=None,
            out_axes=-1,
            axis_size=self.n_heads,
        )()

        # own additions
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm
        else:
            BN = lambda: lambda x, **kwargs: x

        self.batch_norm_1 = BN()
        self.batch_norm_2 = BN()
        self.batch_norm_3 = BN()
        self.obs_norm = RSNorm(self.observation_dim)
        self.r_norm = RSNorm(1)

        self.current_return_max = self.variable(
            "reward_stats", "current_return_max", lambda: jnp.array(0.0, dtype=jnp.float32)
        )

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        if self.is_initializing():
            self.r_norm(jnp.zeros((1,)), update_stats=False)
        x = jnp.squeeze(observations, -1)
        x = normalize_obs(x, self.obs_norm)
        x = jnp.concatenate((x, actions), axis=-1)
        x = self.batch_norm_1(x, use_running_average=use_running_average)
        x = self.embedder(x)
        x = self.batch_norm_2(x, use_running_average=use_running_average)
        x = self.encoder(x)
        x = self.batch_norm_3(x, use_running_average=use_running_average)
        x, info = self.predictor(x)
        return x, info

    def after_critic_update(self, critic_params):
        new_params = tree_map_until_match(
            f=lambda x: l2normalize_layer(x), tree=critic_params, target_re="hyper_dense", keep_values=True
        )
        return new_params

    def update_rolling_stats(self, obs, current_return):
        self.obs_norm(obs, update_stats=True)
        self.r_norm(current_return, update_stats=True)
        self.current_return_max.value = jnp.maximum(self.current_return_max.value, jnp.max(jnp.abs(current_return)))

    def loss(self, reward_stats, pred_log_probs, target_log_probs, reward, done, actor_entropy, gamma):
        reward = normalize_rewards(
            reward,
            self.r_norm,
            reward_stats["current_return_max"][0],
            self.normalized_g_max,
        )

        min_v = -self.normalized_g_max
        max_v = self.normalized_g_max
        reward = reward.reshape(-1, 1)
        done = done.reshape(-1, 1)
        actor_entropy = actor_entropy.reshape(-1, 1)

        bin_values = jnp.linspace(start=min_v, stop=max_v, num=self.num_bins).reshape(1, -1)
        target_bin_values = reward + gamma * (bin_values - actor_entropy) * (1.0 - done)
        target_bin_values = jnp.clip(target_bin_values, min_v, max_v)  # (B, num_bins)

        # update indices
        b = (target_bin_values - min_v) / ((max_v - min_v) / (self.num_bins - 1))
        l = jnp.floor(b)
        l_mask = jax.nn.one_hot(l.reshape(-1), self.num_bins).reshape((-1, self.num_bins, self.num_bins))
        u = jnp.ceil(b)
        u_mask = jax.nn.one_hot(u.reshape(-1), self.num_bins).reshape((-1, self.num_bins, self.num_bins))

        # target label
        _target_probs = jnp.exp(target_log_probs)
        m_l = (_target_probs * (u + (l == u).astype(jnp.float32) - b)).reshape(-1, self.num_bins, 1)
        m_u = (_target_probs * (b - l)).reshape((-1, self.num_bins, 1))
        target_probs = jax.lax.stop_gradient(jnp.sum(m_l * l_mask + m_u * u_mask, axis=1))

        # cross entropy loss
        loss = -jnp.mean(jnp.sum(target_probs * pred_log_probs, axis=1))
        return loss


class RSNorm(nn.Module):
    feature_dim: int

    def setup(self):
        self.mean = self.variable("running_stats", "mean", lambda: jnp.zeros((self.feature_dim,), dtype=jnp.float32))
        self.var = self.variable("running_stats", "var", lambda: jnp.ones((self.feature_dim,), dtype=jnp.float32))
        self.count = self.variable("running_stats", "count", lambda: jnp.array(0.0, dtype=jnp.float32))

    @nn.compact
    def __call__(self, x: Optional[jnp.ndarray] = None, update_stats=False) -> Tuple[jnp.ndarray, jnp.ndarray]:
        if update_stats and x is not None:
            batch_mean = jnp.mean(x, 0)
            batch_var = jnp.var(x, 0)
            batch_count = x.shape[0]

            delta = batch_mean - self.mean.value
            tot_count = self.count.value + batch_count
            m2 = (
                self.var.value * self.count.value
                + batch_var * batch_count
                + delta**2 * self.count.value * batch_count / tot_count
            )

            self.var.value = m2 / tot_count
            self.count.value = tot_count
            self.mean.value = self.mean.value + delta * batch_count / tot_count

        return jax.lax.stop_gradient(self.mean.value), jax.lax.stop_gradient(self.var.value)
