import flax.linen as nn
import jax.numpy as jnp
import jax
from slimsac.algorithms.architectures.simbav1 import RSObservationNorm


class SimbaV2CriticNet(nn.Module):
    hidden_dim = 512
    batch_norm: bool
    n_heads: int = 1
    n_bins = 101
    bins = jnp.linspace(start=-5, stop=5, num=101)

    def setup(self):
        self.reward_normalizer = RSRewardNorm(self.bins[-1])
        # Initialize the reward_normalizer
        self.reward_normalizer(1.0)

    @nn.compact
    def __call__(self, state: jnp.ndarray, action: jnp.ndarray, use_running_average=False) -> jax.Array:
        x = RSObservationNorm()(jnp.squeeze(state))
        x = jnp.concatenate([x, action], -1)
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)

        # -- Embedder -- #
        # Shift: (x.shape[:-1] + (1,)) = (batch_size, 1) OR (1,)
        x = jnp.append(x, jnp.ones((x.shape[:-1] + (1,))) * 3.0, axis=-1)
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        scaler = self.param("scaler_embedder", nn.initializers.constant(jnp.sqrt(2 / self.hidden_dim)), self.hidden_dim)
        x = scaler * x
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)

        # -- Encoder -- #
        for idx_block in range(2):
            res = x

            x = nn.Dense(
                features=self.hidden_dim * 4, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
            )(x)
            scaler = self.param(
                f"scaler_{idx_block}",
                nn.initializers.constant(jnp.sqrt(2 / (self.hidden_dim * 4))),
                self.hidden_dim * 4,
            )
            x = scaler * x
            x = nn.relu(x) + 1e-8
            if self.batch_norm:
                x = nn.BatchNorm(use_running_average)(x)
            x = nn.Dense(
                features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
            )(x)
            x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

            scaler = self.param(
                f"scaler_interp_{idx_block}",
                nn.initializers.constant(1 / jnp.sqrt(self.hidden_dim)),
                self.hidden_dim,
            )
            scale = (1 / 3) / (1 / jnp.sqrt(self.hidden_dim))
            x = res + scale * scaler * (x - res)
            x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        # -- Predictor -- #
        if self.batch_norm:
            x = nn.BatchNorm(use_running_average)(x)
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        scaler = self.param("scaler_predictor", nn.initializers.constant(1.0), self.hidden_dim)
        x = scaler * x
        x = nn.Dense(
            name="last_layer",
            features=self.n_heads * self.n_bins,
            kernel_init=nn.initializers.orthogonal(column_axis=0),
        )(x)
        # Reshape: (x.shape[:-1] + (n_heads, n_bins)) = (batch_size, n_heads, n_bins) OR (n_heads, n_bins)
        x = x.reshape((x.shape[:-1] + (self.n_heads, self.n_bins)))
        return nn.softmax(x, axis=-1)

    def normalize_reward(self, reward):
        return self.reward_normalizer(reward)


class SimbaV2ActorNet(nn.Module):
    action_dim: int
    hidden_dim = 128
    min_log_stds = -10
    max_log_stds = 2

    @nn.compact
    def __call__(self, state: jnp.ndarray, noise_key) -> tuple[jnp.ndarray, jnp.ndarray]:
        x = RSObservationNorm()(jnp.squeeze(state))
        # -- Embedder -- #
        # Shift: (x.shape[:-1] + (1,)) = (batch_size, 1) OR (1,)
        x = jnp.append(x, jnp.ones((x.shape[:-1] + (1,))) * 3.0, axis=-1)
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        scaler = self.param("scaler_embedder", nn.initializers.constant(jnp.sqrt(2 / self.hidden_dim)), self.hidden_dim)
        x = scaler * x
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        # -- Encoder -- #
        res = x
        x = nn.Dense(
            features=self.hidden_dim * 4, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
        )(x)
        scaler = self.param(
            "scaler", nn.initializers.constant(jnp.sqrt(2 / (self.hidden_dim * 4))), self.hidden_dim * 4
        )
        x = scaler * x
        x = nn.relu(x) + 1e-8
        x = nn.Dense(features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False)(x)
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        scaler = self.param("scaler_interp", nn.initializers.constant(1 / jnp.sqrt(self.hidden_dim)), self.hidden_dim)
        scale = (1 / 3) / (1 / jnp.sqrt(self.hidden_dim))
        x = res + scale * scaler * (x - res)
        x = x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.orthogonal(1.0))(x)
        res = x
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.hidden_dim * 4, kernel_init=nn.initializers.he_normal())(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=nn.initializers.he_normal())(x)
        x = res + x
        x = nn.LayerNorm()(x)

        # -- Predictor -- #
        means = nn.Dense(
            features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
        )(x)
        scaler = self.param("scaler_mean", nn.initializers.constant(1.0), self.hidden_dim)
        means = scaler * means
        means = nn.Dense(features=self.action_dim, kernel_init=nn.initializers.orthogonal(column_axis=0))(means)

        if noise_key is None:  # deterministic
            return means, 1
        else:
            stds = nn.Dense(
                features=self.hidden_dim, kernel_init=nn.initializers.orthogonal(column_axis=0), use_bias=False
            )(x)
            scaler = self.param("scaler_mean", nn.initializers.constant(1.0), self.hidden_dim)
            stds = scaler * stds
            log_stds_unclipped = nn.Dense(
                features=self.action_dim, kernel_init=nn.initializers.orthogonal(column_axis=0)
            )(stds)

            # Apply tanh to prediction (output in [-1, 1]) and then scale (output in [min_log_stds, max_log_stds])
            log_stds = self.min_log_stds + (self.max_log_stds - self.min_log_stds) / 2 * (
                1 + nn.tanh(log_stds_unclipped)
            )
            stds = jnp.exp(log_stds)

            noise = jax.random.normal(noise_key, shape=(self.action_dim,))
            action_pre_tanh = means + stds * noise
            action = jnp.tanh(action_pre_tanh)

            # Gaussian log-prob
            log_prob_uncorrected = jax.scipy.stats.norm.logpdf(action_pre_tanh, means, stds * noise)
            # d tanh^{-1}(y) / dy = 1 / (1 - y^2)
            log_prob = log_prob_uncorrected - jnp.log(1 - action**2 + 1e-6)

            return action, jnp.sum(log_prob, axis=-1)


class RSRewardNorm(nn.Module):
    max_bin_value: int

    @nn.compact
    def __call__(self, reward) -> jax.Array:
        mean = self.variable("running_reward_stats", "mean", lambda: jnp.array(0.0, dtype=jnp.float32))
        var = self.variable("running_reward_stats", "var", lambda: jnp.array(1.0, dtype=jnp.float32))
        count = self.variable("running_reward_stats", "count", lambda: jnp.array(1.0, dtype=jnp.float32))
        g = self.variable("running_reward_stats", "G", lambda: jnp.array(0.0, dtype=jnp.float32))
        g_max = self.variable("running_reward_stats", "G_max", lambda: jnp.array(0.0, dtype=jnp.float32))

        return reward / jnp.maximum(jnp.sqrt(var.value + 1e-8), g_max.value / self.max_bin_value)


@jax.jit
def update_g_g_max_stats(reward, episode_end, gamma, stats):
    # episode_end and not terminate to reinitialize G at the start of each episode
    new_g = gamma * (1 - episode_end) * stats["G"] + reward
    return {"G": new_g, "g_max": jnp.maximum(stats["G_max"], jnp.abs(new_g))}
