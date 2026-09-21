"""A small PPO implementation.

Deliberately one readable file rather than a dependency on a large RL
framework: the training loop is part of what this project is demonstrating,
and a reader should be able to see exactly what the policy is optimizing
without chasing it through someone else's abstractions.

Standard clipped-surrogate PPO with GAE, observation normalization, and a
state-independent diagonal Gaussian policy.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn


@dataclasses.dataclass
class PPOConfig:
    steps_per_env: int = 128
    epochs: int = 3
    minibatches: int = 4
    # At 50 Hz decisions, 0.99 is a two-second horizon — shorter than the
    # thing being learned. Balance pays off over several seconds, so the
    # discount has to reach that far or the policy optimizes per-step reward
    # and lets itself fall.
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    value_coefficient: float = 0.5
    # Zero. The action is a residual in radians applied to a robot that is
    # already marginally stable; an entropy bonus inflates the exploration
    # noise and the policy shakes itself over before it learns anything.
    # The log-std is a learned parameter and can widen on its own if that
    # actually helps.
    entropy_coefficient: float = 0.0
    max_grad_norm: float = 1.0
    learning_rate: float = 1e-4
    # Stop an update early once the new policy has moved this far from the
    # old one. Without it, clip fractions ran at 0.8 -- four fifths of every
    # batch pinned to the clip boundary, which is PPO taking steps far
    # larger than it is meant to and the reason the first runs diverged.
    target_kl: float = 0.015
    # exp(-3.5) ~ 0.03, so under a hundredth of a radian of initial noise on
    # a leg joint. The baseline this sits on top of already stands; a policy
    # that starts by shaking it is a policy that starts below zero and has to
    # climb back.
    initial_log_std: float = -3.5


class RunningNormalizer:
    """Streaming mean and variance, so observations stay O(1) for the network.

    Kept in the policy's own state and exported with it: a policy whose
    normalizer does not travel with it produces garbage the moment it runs
    anywhere else.
    """

    def __init__(self, size: int, epsilon: float = 1e-4):
        self.mean = np.zeros(size, dtype=np.float64)
        self.var = np.ones(size, dtype=np.float64)
        self.count = epsilon

    def update(self, batch: np.ndarray) -> None:
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.mean
        total = self.count + batch_count

        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        self.var = (m_a + m_b + delta**2 * self.count * batch_count / total) / total
        self.count = total

    def normalize(self, batch: np.ndarray) -> np.ndarray:
        return np.clip((batch - self.mean) / np.sqrt(self.var + 1e-8), -10.0, 10.0)


def layer_init(layer: nn.Linear, std: float = np.sqrt(2)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_size: int, hidden: int = 256,
                 # exp(-3.5) ~ 0.03, so under a hundredth of a radian of initial noise on
    # a leg joint. The baseline this sits on top of already stands; a policy
    # that starts by shaking it is a policy that starts below zero and has to
    # climb back.
    initial_log_std: float = -3.5):
        super().__init__()
        self.actor = nn.Sequential(
            layer_init(nn.Linear(observation_size, hidden)),
            nn.ELU(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.ELU(),
            # Small output weights so an untrained policy is close to zero
            # residual, which is the baseline controller's behaviour.
            layer_init(nn.Linear(hidden, action_size), std=0.01),
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(observation_size, hidden)),
            nn.ELU(),
            layer_init(nn.Linear(hidden, hidden)),
            nn.ELU(),
            layer_init(nn.Linear(hidden, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((action_size,), initial_log_std))

    def forward(self, observations: torch.Tensor):
        return self.actor(observations), self.critic(observations).squeeze(-1)

    def distribution(self, observations: torch.Tensor) -> torch.distributions.Normal:
        mean = self.actor(observations)
        return torch.distributions.Normal(mean, self.log_std.exp())

    def act(self, observations: torch.Tensor):
        distribution = self.distribution(observations)
        actions = distribution.sample()
        return (
            actions,
            distribution.log_prob(actions).sum(-1),
            self.critic(observations).squeeze(-1),
        )

    def evaluate(self, observations: torch.Tensor, actions: torch.Tensor):
        distribution = self.distribution(observations)
        return (
            distribution.log_prob(actions).sum(-1),
            distribution.entropy().sum(-1),
            self.critic(observations).squeeze(-1),
        )


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps, envs = rewards.shape
    advantages = np.zeros_like(rewards)
    last_advantage = np.zeros(envs)

    for t in reversed(range(steps)):
        next_values = last_values if t == steps - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * not_done - values[t]
        last_advantage = delta + gamma * gae_lambda * not_done * last_advantage
        advantages[t] = last_advantage

    return advantages, advantages + values


class PPO:
    def __init__(self, policy: ActorCritic, config: PPOConfig, device: torch.device):
        self.policy = policy
        self.config = config
        self.device = device
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)

    def update(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
    ) -> dict[str, float]:
        cfg = self.config
        flat = lambda x: torch.as_tensor(  # noqa: E731
            x.reshape(-1, *x.shape[2:]), dtype=torch.float32, device=self.device
        )

        b_obs = flat(observations)
        b_actions = flat(actions)
        b_log_probs = flat(log_probs)
        b_advantages = flat(advantages)
        b_returns = flat(returns)
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        batch_size = b_obs.shape[0]
        minibatch_size = batch_size // cfg.minibatches
        indices = np.arange(batch_size)

        stats = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "clip_fraction": 0.0,
            "approx_kl": 0.0,
        }
        updates = 0
        stop = False

        for _ in range(cfg.epochs):
            if stop:
                break
            np.random.shuffle(indices)
            for start in range(0, batch_size, minibatch_size):
                batch = indices[start : start + minibatch_size]
                new_log_probs, entropy, values = self.policy.evaluate(
                    b_obs[batch], b_actions[batch]
                )

                log_ratio = new_log_probs - b_log_probs[batch]
                ratio = log_ratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                surrogate = b_advantages[batch] * ratio
                clipped = b_advantages[batch] * torch.clamp(
                    ratio, 1 - cfg.clip_range, 1 + cfg.clip_range
                )
                policy_loss = -torch.min(surrogate, clipped).mean()
                value_loss = nn.functional.mse_loss(values, b_returns[batch])
                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    + cfg.value_coefficient * value_loss
                    - cfg.entropy_coefficient * entropy_loss
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.detach().item()
                stats["value_loss"] += value_loss.detach().item()
                stats["entropy"] += entropy_loss.detach().item()
                stats["clip_fraction"] += (
                    ((ratio - 1).abs() > cfg.clip_range).float().mean().detach().item()
                )
                stats["approx_kl"] += approx_kl
                updates += 1

                if approx_kl > cfg.target_kl * 1.5:
                    stop = True
                    break

        return {key: value / max(1, updates) for key, value in stats.items()}
