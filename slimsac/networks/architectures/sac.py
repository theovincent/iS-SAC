from typing import Sequence, Tuple, Dict, Any

import flax.linen as nn
import jax.numpy as jnp
import jax

from slimsac.networks.architectures.batch_renorm import BatchRenorm


class CriticNet(nn.Module):
    features: Sequence[int]
    n_heads: int
    layer_norm: bool
    batch_norm_mode: str  # choices ("", "bn", "brn")

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray,
        use_running_average=False,
    ) -> Tuple[jnp.ndarray, Dict[str, Any]]:
        if "bn" in self.batch_norm_mode:
            BN = nn.BatchNorm
        elif "brn" in self.batch_norm_mode:
            BN = BatchRenorm

        x = jnp.squeeze(observations, -1)
        x = jnp.concatenate((x, actions), axis=-1)

        if self.batch_norm_mode in ["bn", "brn"]:
            x = BN(use_running_average=use_running_average)(x)

        for feature in self.features:
            x = nn.Dense(feature)(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)

            if self.batch_norm_mode in ["bn", "brn"]:
                x = BN(use_running_average=use_running_average)(x)

        return nn.Dense(self.n_heads)(x).squeeze(-1), {}

    def after_critic_update(self, critic_params):
        return critic_params

    def update_rolling_stats(self, obs, current_return):
        pass


class ActorNet(nn.Module):
    features: Sequence[int]
    action_dim: int
    log_std_min: float = -20
    log_std_max: float = 2

    @nn.compact
    def __call__(self, x: jnp.ndarray, noise_key=None) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = jnp.squeeze(x)
        for feature in self.features:
            x = nn.Dense(feature)(x)
            x = nn.relu(x)

        mean = nn.Dense(self.action_dim)(x)
        log_std = nn.Dense(self.action_dim)(x)
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)
        std = jnp.exp(log_std)

        if noise_key is None:
            pre_tanh = mean  # deterministic
        else:
            noise = jax.random.normal(noise_key, shape=std.shape)
            pre_tanh = mean + std * noise

        action = jnp.tanh(pre_tanh)

        # Gaussian log-prob
        log_prob = -0.5 * (((pre_tanh - mean) / std) ** 2 + 2 * log_std + jnp.log(2 * jnp.pi))
        log_prob = jnp.sum(log_prob, axis=-1)

        # Tanh correction
        log_prob -= jnp.sum(2.0 * (jnp.log(2.0) - pre_tanh - nn.softplus(-2.0 * pre_tanh)), axis=-1)

        return action, log_prob
