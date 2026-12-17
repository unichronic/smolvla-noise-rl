"""Hook SmolVLA's flow-matching sampler so an RL agent picks its starting noise.

How it works:
- SmolVLA's ``model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None)``
  denoises a noise tensor of shape (B, chunk_size, max_action_dim) into an action chunk.
- We wrap that method. Before each chunk we compute a feature vector from the same inputs
  (masked mean of the VLM prefix embeddings, plus the padded state), ask the agent for noise,
  and pass it in. The VLA itself is untouched and frozen.
- Every call is recorded as one decision, so after a LeRobot rollout we can turn the per-step
  rewards into chunk-level transitions for SAC.

Only the first ``steer_steps`` x ``steer_dims`` entries of the noise are chosen by the agent:
those are the steps that actually get executed and the real action dims (7 for LIBERO). The rest
is fixed (zeros by default), which keeps the agent's action space small (70 dims, not 1,600).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class SteerConfig:
    steer_steps: int = 10  # must equal the policy's n_action_steps
    steer_dims: int = 7  # real action dims (LIBERO: 6 EEF delta + gripper)
    fill: str = "zeros"  # "zeros" or "gaussian" for the noise entries the agent doesn't pick
    # "agent": the SAC actor picks noise. "base": standard N(0, 1) noise, i.e. the unmodified VLA.
    mode: str = "agent"
    deterministic: bool = False  # True at evaluation time
    # Append the episode time (decision index * steer_steps / time_norm) to the features, so the
    # critic can tell an early chunk from a late one (a failed early chunk still leaves time to retry,
    # a failed late one doesn't). Call ``reset_episode()`` before every rollout.
    time_feature: bool = True
    time_norm: float = 300.0  # roughly LIBERO's episode length in env steps

    @property
    def act_dim(self) -> int:
        return self.steer_steps * self.steer_dims


@dataclass
class DecisionLog:
    feats: list[Tensor] = field(default_factory=list)  # each (B, F), on CPU, float32
    acts: list[Tensor] = field(default_factory=list)  # each (B, A), on CPU

    def clear(self) -> None:
        self.feats.clear()
        self.acts.clear()


def prefix_features(model, images, img_masks, lang_tokens, lang_masks, state) -> Tensor:
    """Masked mean of SmolVLA's prefix embeddings, concatenated with the (padded, normalized) state."""
    prefix_embs, prefix_pad_masks, _ = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
    m = prefix_pad_masks.to(prefix_embs.dtype).unsqueeze(-1)
    pooled = (prefix_embs * m).sum(1) / m.sum(1).clamp_min(1.0)
    return torch.cat([pooled.float(), state.float().flatten(1)], dim=-1)


class NoiseSteerer:
    """Wraps ``policy.model.sample_actions``. Call ``install()`` once, ``uninstall()`` to restore."""

    def __init__(
        self,
        policy,
        cfg: SteerConfig,
        agent_act: Callable[[Tensor, bool], Tensor] | None,
        feature_fn: Callable[..., Tensor] = prefix_features,
    ):
        self.policy = policy
        self.model = policy.model
        self.cfg = cfg
        self.agent_act = agent_act  # (feats on device, deterministic) -> (B, act_dim) noise values
        self.feature_fn = feature_fn
        self.log = DecisionLog()
        self._orig = None
        self.record = True
        self.k = 0  # decision index within the current batch of episodes

    def reset_episode(self) -> None:
        self.k = 0

    def build_noise(self, agent_noise: Tensor | None, bsize: int, device) -> Tensor:
        mcfg = self.model.config
        shape = (bsize, mcfg.chunk_size, mcfg.max_action_dim)
        if self.cfg.mode == "base" or agent_noise is None:
            return torch.randn(shape, device=device)
        noise = torch.randn(shape, device=device) if self.cfg.fill == "gaussian" else torch.zeros(shape, device=device)
        s, d = self.cfg.steer_steps, self.cfg.steer_dims
        noise[:, :s, :d] = agent_noise.view(bsize, s, d).to(device=device, dtype=noise.dtype)
        return noise

    def install(self) -> None:
        if self._orig is not None:
            return
        self._orig = self.model.sample_actions
        steerer = self

        def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
            bsize, device = state.shape[0], state.device
            agent_noise = None
            feats = None
            if steerer.cfg.mode == "agent" or steerer.record:
                with torch.no_grad():
                    feats = steerer.feature_fn(steerer.model, images, img_masks, lang_tokens, lang_masks, state)
                    if steerer.cfg.time_feature:
                        tcol = torch.full((bsize, 1), steerer.k * steerer.cfg.steer_steps / steerer.cfg.time_norm,
                                          device=feats.device, dtype=feats.dtype)
                        feats = torch.cat([feats, tcol], dim=-1)
            steerer.k += 1
            if steerer.cfg.mode == "agent":
                agent_noise = steerer.agent_act(feats.float(), steerer.cfg.deterministic)
            noise = steerer.build_noise(agent_noise, bsize, device)
            if steerer.record and feats is not None:
                steerer.log.feats.append(feats.detach().float().cpu())
                if agent_noise is None:  # base mode: log the executed part of the Gaussian noise
                    s, d = steerer.cfg.steer_steps, steerer.cfg.steer_dims
                    agent_noise = noise[:, :s, :d].reshape(bsize, -1)
                steerer.log.acts.append(agent_noise.detach().float().cpu())
            return steerer._orig(images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs)

        self.model.sample_actions = sample_actions

    def uninstall(self) -> None:
        if self._orig is not None:
            self.model.sample_actions = self._orig
            self._orig = None


def chunk_transitions(
    log: DecisionLog, success: Tensor, done: Tensor, n_action_steps: int
) -> dict[str, Tensor] | None:
    """Turn one rollout's decisions plus per-step success/done into SAC transitions.

    success, done: (B, T) bool tensors from LeRobot's ``rollout``. Decision k starts at step
    k * n_action_steps (all sub-envs refill their action queue on the same step).
    Reward is 1 for the chunk in which the task first succeeds, else 0. That chunk is terminal.
    A chunk cut off by the time limit has no next decision and is dropped.
    """
    K = len(log.feats)
    if K == 0:
        return None
    B, T = success.shape
    success, done = success.bool(), done.bool()
    # first step at which each env is done (T if never)
    ar = torch.arange(T).expand(B, T)
    end = torch.where(done, ar, torch.full_like(ar, T)).min(1).values
    first_succ = torch.where(success, ar, torch.full_like(ar, T)).min(1).values

    obs, act, rew, nxt, dn = [], [], [], [], []
    for k in range(K):
        t0 = k * n_action_steps
        t1 = t0 + n_action_steps
        for b in range(B):
            if t0 > end[b] or t0 >= T:
                continue  # env already finished before this decision (frozen, transition is junk)
            succ_here = bool(t0 <= first_succ[b] < t1)
            if succ_here:
                r, d, nf = 1.0, 1.0, log.feats[k][b]
            else:
                ended_here = bool(end[b] < t1)
                if ended_here or k + 1 >= K:
                    continue  # time limit, no next decision to bootstrap from
                r, d, nf = 0.0, 0.0, log.feats[k + 1][b]
            obs.append(log.feats[k][b])
            act.append(log.acts[k][b])
            rew.append(r)
            nxt.append(nf)
            dn.append(d)
    if not obs:
        return None
    return {
        "obs": torch.stack(obs),
        "act": torch.stack(act),
        "rew": torch.tensor(rew),
        "next_obs": torch.stack(nxt),
        "done": torch.tensor(dn),
    }
