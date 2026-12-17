"""Soft Actor-Critic over a frozen VLA's starting noise (DSRL-style).

The "action" here is not a robot action. It is the noise vector that SmolVLA's flow-matching
action expert starts denoising from. The VLA stays frozen; only these small networks train.

Pure PyTorch, no LeRobot import, so it can be unit-tested on CPU.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def mlp(in_dim: int, out_dim: int, hidden: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Outputs noise in [-action_scale, action_scale] via a tanh-squashed Gaussian."""

    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, depth: int, action_scale: float):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden, depth)
        self.action_scale = action_scale
        # Start near zero mean so early steering stays close to the base policy.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor]:
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        u = mean if deterministic else mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        # log-prob of the squashed sample (change of variables), summed over action dims
        log_prob = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        log_prob = log_prob - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
        return a * self.action_scale, log_prob


class TwinQ(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, depth: int):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden, depth)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden, depth)

    def forward(self, obs: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


@dataclass
class SACConfig:
    hidden: int = 256
    depth: int = 2
    action_scale: float = 1.5
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    init_alpha: float = 0.1
    # Target entropy per action dim. -1 is the usual SAC default; noise spaces are large,
    # so a less negative target keeps exploration going.
    target_entropy_per_dim: float = -1.0
    # Leave the entropy bonus out of the critic's target. With sparse success rewards, the bonus
    # makes longer (failed) episodes look better than short successful ones.
    backup_entropy: bool = False


class SAC(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig):
        super().__init__()
        self.cfg = cfg
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.actor = SquashedGaussianActor(obs_dim, act_dim, cfg.hidden, cfg.depth, cfg.action_scale)
        self.critic = TwinQ(obs_dim, act_dim, cfg.hidden, cfg.depth)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.init_alpha)))
        self.target_entropy = cfg.target_entropy_per_dim * act_dim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False) -> Tensor:
        a, _ = self.actor(obs, deterministic=deterministic)
        return a

    def update(self, batch: dict[str, Tensor]) -> dict[str, float]:
        obs, act, rew = batch["obs"], batch["act"], batch["rew"]
        next_obs, done = batch["next_obs"], batch["done"]

        with torch.no_grad():
            next_a, next_logp = self.actor(next_obs)
            tq1, tq2 = self.critic_target(next_obs, next_a)
            target_v = torch.min(tq1, tq2)
            if self.cfg.backup_entropy:
                target_v = target_v - self.alpha * next_logp
            target_q = rew + self.cfg.gamma * (1.0 - done) * target_v

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        new_a, logp = self.actor(obs)
        q1_pi, q2_pi = self.critic(obs, new_a)
        actor_loss = (self.alpha.detach() * logp - torch.min(q1_pi, q2_pi)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.lerp_(p, self.cfg.tau)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha.item(),
            "q_mean": q1.mean().item(),
            "entropy": -logp.mean().item(),
        }

    def state_dict_full(self) -> dict:
        return {
            "model": self.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "cfg": self.cfg.__dict__,
        }

    @classmethod
    def from_state_dict_full(cls, sd: dict, device: torch.device | str = "cpu") -> "SAC":
        sac = cls(sd["obs_dim"], sd["act_dim"], SACConfig(**sd["cfg"])).to(device)
        sac.load_state_dict(sd["model"])
        # optimizers load after the move, so their state lands on the same device as the params
        sac.actor_opt.load_state_dict(sd["actor_opt"])
        sac.critic_opt.load_state_dict(sd["critic_opt"])
        sac.alpha_opt.load_state_dict(sd["alpha_opt"])
        return sac


class ReplayBuffer:
    """Ring buffer on CPU. Observations stored in float16 to fit a Kaggle session's RAM."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.obs = torch.zeros(capacity, obs_dim, dtype=torch.float16)
        self.next_obs = torch.zeros(capacity, obs_dim, dtype=torch.float16)
        self.act = torch.zeros(capacity, act_dim)
        self.rew = torch.zeros(capacity)
        self.done = torch.zeros(capacity)

    def add(self, obs: Tensor, act: Tensor, rew: Tensor, next_obs: Tensor, done: Tensor) -> None:
        n = obs.shape[0]
        for i in range(n):  # n is small (one rollout's transitions)
            j = self.ptr
            self.obs[j] = obs[i].to(torch.float16)
            self.next_obs[j] = next_obs[i].to(torch.float16)
            self.act[j], self.rew[j], self.done[j] = act[i], rew[i], done[i]
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device | str) -> dict[str, Tensor]:
        idx = torch.randint(0, self.size, (batch_size,))
        return {
            "obs": self.obs[idx].float().to(device),
            "act": self.act[idx].to(device),
            "rew": self.rew[idx].to(device),
            "next_obs": self.next_obs[idx].float().to(device),
            "done": self.done[idx].to(device),
        }

    def state_dict(self) -> dict:
        s = self.size
        return {k: getattr(self, k)[:s].clone() for k in ("obs", "next_obs", "act", "rew", "done")} | {
            "ptr": self.ptr
        }

    def load_state_dict(self, sd: dict) -> None:
        s = sd["obs"].shape[0]
        for k in ("obs", "next_obs", "act", "rew", "done"):
            getattr(self, k)[:s] = sd[k]
        self.size, self.ptr = s, sd["ptr"] % self.capacity
