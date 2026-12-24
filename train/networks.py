"""
Policy & Asymmetric Critic networks + GPU RunningMeanStd for Lagoon Racer PPO.
"""
from __future__ import annotations

import math
from typing import Optional
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal


class RunningMeanStd(nn.Module):
    """GPU-resident parallel Welford running mean/variance normalizer with safe std floor."""

    def __init__(self, dim: int, eps: float = 1e-5, clip: float = 10.0, min_var: float = 0.04):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.full((dim,), 1e-4, dtype=torch.float32))
        self.eps = eps
        self.clip = clip
        self.min_var = min_var

    @torch.no_grad()
    def update(self, x: torch.Tensor, active_end: Optional[int] = None):
        flat = x.reshape(-1, x.shape[-1]).float()
        batch_count = flat.shape[0]
        if batch_count == 0:
            return
        d = flat.shape[-1] if active_end is None else active_end
        sub = flat[:, :d]
        batch_mean = sub.mean(dim=0)
        batch_var = sub.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean[:d]
        c_old = self.count[:d]
        tot_count = c_old + batch_count
        new_mean = self.mean[:d] + delta * (batch_count / tot_count)
        m_a = self.var[:d] * c_old
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * c_old * batch_count / tot_count
        self.mean[:d].copy_(new_mean)
        self.var[:d].copy_(m2 / tot_count)
        self.count[:d].copy_(tot_count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (x - self.mean) * torch.rsqrt(torch.clamp(self.var, min=self.min_var) + self.eps)
        return torch.clamp(out, -self.clip, self.clip)


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class LagoonActorCritic(nn.Module):
    """
    Actor consumes 128-dim egocentric obs (deployable directly in JS).
    Asymmetric Critic consumes 128-dim obs + 32-dim privileged race state.
    Action space:
      - st in [-1, 1] via tanh(Normal(mu_st, std_st))
      - th in [-1, 1] via tanh(Normal(mu_th, std_th))
      - bo in {0, 1}  via Bernoulli(logits=bo_logit)
    """

    def __init__(self, obs_dim: int = 128, priv_dim: int = 32, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.priv_dim = priv_dim
        self.hidden = hidden

        self.obs_rms = RunningMeanStd(obs_dim)
        self.priv_rms = RunningMeanStd(priv_dim)

        self.actor_ln = nn.LayerNorm(obs_dim)
        self.actor_fc1 = _ortho_init(nn.Linear(obs_dim, hidden))
        self.actor_fc2 = _ortho_init(nn.Linear(hidden, hidden))
        self.actor_head = _ortho_init(nn.Linear(hidden, 3), gain=0.01)
        # Mildly positive initial throttle bias (+1.2) and conservative initial boost (-1.2)
        with torch.no_grad():
            self.actor_head.bias[0] = 0.0
            self.actor_head.bias[1] = 1.2
            self.actor_head.bias[2] = -1.2

        self.log_std = nn.Parameter(torch.tensor([-0.3, -0.5], dtype=torch.float32))

        self.critic_ln = nn.LayerNorm(obs_dim + priv_dim)
        self.critic_fc1 = _ortho_init(nn.Linear(obs_dim + priv_dim, hidden))
        self.critic_fc2 = _ortho_init(nn.Linear(hidden, hidden))
        self.critic_head = _ortho_init(nn.Linear(hidden, 1), gain=1.0)
        self.act = nn.SiLU()

    def _actor_logits(self, obs_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.actor_fc1(self.actor_ln(obs_n)))
        h = self.act(self.actor_fc2(h))
        raw = self.actor_head(h)
        # Soft-bound pre-tanh mean to (-5, 5) so gradients stay healthy while tanh reaches +-0.9999
        mu = 5.0 * torch.tanh(raw[..., :2] / 5.0)
        bo_logit = torch.clamp(raw[..., 2], -8.0, 8.0)
        return mu, bo_logit

    def get_value(self, obs: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        obs_n = self.obs_rms(obs)
        priv_n = self.priv_rms(priv)
        x = torch.cat([obs_n, priv_n], dim=-1)
        h = self.act(self.critic_fc1(self.critic_ln(x)))
        h = self.act(self.critic_fc2(h))
        return self.critic_head(h).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        priv: Optional[torch.Tensor] = None,
        raw_z: Optional[torch.Tensor] = None,
        bo_act: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        obs_n = self.obs_rms(obs)
        mu, bo_logit = self._actor_logits(obs_n)
        log_std = torch.clamp(self.log_std, -2.5, 0.2)
        std = torch.exp(log_std)

        dist_c = Normal(mu, std)
        dist_b = Bernoulli(logits=bo_logit)

        if raw_z is None:
            if deterministic:
                raw_z = mu
                bo_act = (bo_logit > 0.0).to(torch.float32)
            else:
                raw_z = dist_c.sample()
                bo_act = dist_b.sample()

        # Tanh-squashed continuous actions in (-1, 1)
        act_c = torch.tanh(raw_z)
        st = act_c[..., 0]
        th = act_c[..., 1]
        bo = bo_act > 0.5

        # Note: Jacobian of fixed bijection tanh(z) cancels identically in PPO ratio log_pi_new - log_pi_old
        log_prob = dist_c.log_prob(raw_z).sum(dim=-1) + dist_b.log_prob(bo_act)
        entropy = dist_c.entropy().sum(dim=-1) + dist_b.entropy()

        value = None
        if priv is not None:
            priv_n = self.priv_rms(priv)
            x = torch.cat([obs_n, priv_n], dim=-1)
            h = self.act(self.critic_fc1(self.critic_ln(x)))
            h = self.act(self.critic_fc2(h))
            value = self.critic_head(h).squeeze(-1)

        return st, th, bo, raw_z, bo_act, log_prob, entropy, value
