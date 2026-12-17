"""CPU tests for the RL core. No GPU, simulator or Hugging Face download needed.

Run: python -m pytest tests -q
"""

import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_rl.sac import SAC, ReplayBuffer, SACConfig  # noqa: E402
from vla_rl.steering import DecisionLog, NoiseSteerer, SteerConfig, chunk_transitions  # noqa: E402


# ---------- a fake SmolVLA with the same call pattern as lerobot 0.7.1 ----------
class FakeFlowModel:
    """Mimics VLAFlowMatching: embed_prefix(...) and sample_actions(..., noise=None)."""

    def __init__(self, chunk=50, max_dim=32, hidden=16):
        self.config = SimpleNamespace(chunk_size=chunk, max_action_dim=max_dim)
        self.hidden = hidden
        self.seen_noise = []

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        b = state.shape[0]
        embs = torch.ones(b, 5, self.hidden) * images.mean()
        pad = torch.tensor([[1, 1, 1, 0, 0]] * b, dtype=torch.bool)
        return embs, pad, torch.zeros_like(pad)

    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        self.seen_noise.append(noise.clone())
        return noise * 0.5  # "denoised" chunk


class FakePolicy:
    """Mimics SmolVLAPolicy.select_action's queue: one model call per n_action_steps."""

    def __init__(self, model, n_action_steps):
        self.model, self.n = model, n_action_steps
        self.q = deque()

    def select_action(self, b):
        if not self.q:
            chunk = self.model.sample_actions(b["img"], None, None, None, b["state"])
            self.q.extend(chunk[:, : self.n, :7].transpose(0, 1))
        return self.q.popleft()


def test_steerer_injects_agent_noise_once_per_chunk():
    model = FakeFlowModel()
    policy = FakePolicy(model, n_action_steps=10)
    calls = []

    def agent(feats, det):
        calls.append(feats.shape)
        return torch.full((feats.shape[0], 70), 0.3)

    st = NoiseSteerer(policy, SteerConfig(steer_steps=10, steer_dims=7, mode="agent"), agent)
    st.install()
    for _ in range(25):  # 25 steps -> 3 chunks
        policy.select_action({"img": torch.rand(2, 3, 4, 4), "state": torch.rand(2, 32)})
    assert len(model.seen_noise) == 3 and len(calls) == 3
    n = model.seen_noise[0]
    assert n.shape == (2, 50, 32)
    assert torch.allclose(n[:, :10, :7], torch.full((2, 10, 7), 0.3))
    assert torch.count_nonzero(n[:, 10:, :]) == 0 and torch.count_nonzero(n[:, :, 7:]) == 0
    assert len(st.log.feats) == 3 and st.log.feats[0].shape == (2, 16 + 32 + 1)
    assert torch.allclose(st.log.feats[2][:, -1], torch.full((2,), 2 * 10 / 300.0))
    st.uninstall()
    assert policy.model.sample_actions == model.sample_actions


def test_base_mode_uses_gaussian_and_logs_executed_part():
    model = FakeFlowModel()
    policy = FakePolicy(model, 10)
    st = NoiseSteerer(policy, SteerConfig(mode="base"), agent_act=None)
    st.install()
    policy.select_action({"img": torch.rand(3, 3, 4, 4), "state": torch.rand(3, 32)})
    n = model.seen_noise[0]
    assert n.std() > 0.5  # standard normal, not zeros
    assert torch.allclose(st.log.acts[0], n[:, :10, :7].reshape(3, -1))


def test_chunk_transitions_rewards_terminals_and_dropping():
    n, K, T = 10, 3, 30
    log = DecisionLog()
    for k in range(K):
        log.feats.append(torch.full((3, 4), float(k)))
        log.acts.append(torch.full((3, 2), float(k)))
    success = torch.zeros(3, T, dtype=torch.bool)
    done = torch.zeros(3, T, dtype=torch.bool)
    # env0 succeeds at step 14 (chunk 1); env1 never succeeds, times out at 29; env2 succeeds at step 3
    success[0, 14] = True
    done[0, 14] = True
    done[1, 29] = True
    success[2, 3] = True
    done[2, 3] = True
    tr = chunk_transitions(log, success, done, n)
    # env0: chunk0 (r0, next=feat1), chunk1 (r1, terminal). env1: chunk0, chunk1; chunk2 dropped (time limit).
    # env2: chunk0 (r1, terminal); chunks 1-2 skipped (already done).
    assert sorted(tr["rew"].tolist()) == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert tr["obs"].shape[0] == 5
    assert tr["done"].sum().item() == 2
    term = tr["done"].bool()
    assert torch.all(tr["rew"][term] == 1.0)
    nonterm = ~term
    assert torch.allclose(tr["next_obs"][nonterm][:, 0], tr["obs"][nonterm][:, 0] + 1)


def test_sac_learns_contextual_bandit():
    """Reward = 1 when the noise's sign matches the sign of obs[0]. SAC should learn it."""
    torch.manual_seed(0)
    sac = SAC(obs_dim=4, act_dim=2, cfg=SACConfig(hidden=64, gamma=0.0, lr=1e-3, init_alpha=0.05))
    buf = ReplayBuffer(5000, 4, 2)
    for _ in range(40):
        obs = torch.randn(64, 4)
        act = sac.act(obs)
        rew = ((act[:, 0] * obs[:, 0]) > 0).float()
        buf.add(obs, act, rew, obs, torch.ones(64))
        for _ in range(20):
            sac.update(buf.sample(128, "cpu"))
    obs = torch.randn(500, 4)
    acc = ((sac.act(obs, deterministic=True)[:, 0] * obs[:, 0]) > 0).float().mean().item()
    assert acc > 0.9, acc


def test_checkpoint_roundtrip():
    sac = SAC(6, 3, SACConfig(hidden=32))
    buf = ReplayBuffer(100, 6, 3)
    buf.add(torch.randn(10, 6), torch.randn(10, 3), torch.ones(10), torch.randn(10, 6), torch.zeros(10))
    sac.update(buf.sample(8, "cpu"))
    sac2 = SAC.from_state_dict_full(sac.state_dict_full())
    o = torch.randn(4, 6)
    assert torch.allclose(sac.act(o, True), sac2.act(o, True))
    buf2 = ReplayBuffer(100, 6, 3)
    buf2.load_state_dict(buf.state_dict())
    assert buf2.size == 10 and torch.allclose(buf2.obs[:10], buf.obs[:10])
    sac2.update(buf2.sample(8, "cpu"))  # optimizer state usable after reload
