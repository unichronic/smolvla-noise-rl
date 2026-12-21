"""Drive scripts/train_dsrl.py's main loop with a fake env and policy: training, eval, checkpoint, resume."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import train_dsrl  # noqa: E402
from test_dsrl_core import FakeFlowModel, FakePolicy  # noqa: E402

T = 40


def fake_build(args):
    policy = FakePolicy(FakeFlowModel(), args.n_action_steps)
    envs = {"libero_object": {0: "env0", 1: "env1"}}
    return envs, None, None, policy, None, None


def fake_rollout(env, policy, procs, seeds, amp, device):
    """Success at step 5 (inside the first chunk, so the task is Markov) when the executed noise of the first chunk has a positive mean."""
    b = len(seeds)
    policy.q.clear()
    succ = torch.zeros(b, T, dtype=torch.bool)
    done = torch.zeros(b, T, dtype=torch.bool)
    done[:, -1] = True
    for t in range(T):
        policy.select_action({"img": torch.rand(b, 3, 4, 4), "state": torch.randn(b, 32)})
        if t == 0:
            first = policy.model.seen_noise[-1][:, :10, :7].mean(dim=(1, 2))
    good = first > 0
    succ[good, 5] = True
    done[good, 5] = True
    return {"success": succ, "done": done}


def run(tmp, *extra):
    train_dsrl.build = fake_build
    train_dsrl.run_rollout = fake_rollout
    sys.argv = ["train_dsrl.py", "--policy_path", "x", "--device", "cpu", "--out", str(tmp), "--n_envs", "8",
                "--batch_size", "32", "--updates_per_iter", "16", "--warmup_iterations", "4",
                "--episodes_per_task", "8", *extra]
    train_dsrl.main()


def test_train_eval_resume(tmp_path):
    run(tmp_path, "--mode", "eval_base")
    base = json.loads((tmp_path / "eval_base.json").read_text())["success_rate"]
    run(tmp_path, "--mode", "train", "--iterations", "30", "--eval_every", "0", "--save_every", "5")
    ck = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert ck["iteration"] == 30 and ck["buffer"]["obs"].shape[0] > 0
    run(tmp_path, "--mode", "train", "--iterations", "60", "--eval_every", "0")  # resumes at 30
    ck = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert ck["iteration"] == 60
    run(tmp_path, "--mode", "eval_agent")
    agent = json.loads((tmp_path / "eval_agent.json").read_text())["success_rate"]
    assert 0.2 < base < 0.8  # random noise sign: about half
    assert agent > 0.9, (base, agent)


def test_record_replays_spec_batches(tmp_path, monkeypatch):
    """--mode record replays each listed batch with the trained agent and writes one clip per episode."""
    pytest.importorskip("PIL")
    run(tmp_path, "--mode", "train", "--iterations", "60", "--eval_every", "0")
    calls = []

    def fake_frames(env, policy, procs, seeds, amp, device):
        out = fake_rollout(env, policy, procs, seeds, amp, device)
        calls.append(list(seeds))
        return out, torch.randint(0, 255, (len(seeds), T + 1, 16, 16, 3), dtype=torch.uint8).numpy(), 30

    written = []
    monkeypatch.setattr(train_dsrl, "run_rollout_frames", fake_frames)
    monkeypatch.setattr(train_dsrl, "write_clip", lambda path, frames, fps: written.append((path.name, len(frames))))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"clips": [{"task": 1, "batch_start": 101004, "steer": "agent", "why": ["x"]},
                                          {"task": 0, "batch_start": 100000, "steer": "base", "why": []}]}))
    run(tmp_path, "--mode", "record", "--record_spec", str(spec))
    man = json.loads((tmp_path / "videos" / "manifest.json").read_text())
    assert calls == [list(range(101004, 101012)), list(range(100000, 100008))]  # n_envs=8 in run()
    assert len(man) == 16 and len(written) == 16
    assert sum(m["success"] for m in man if m["steer"] == "agent") >= 7  # the trained agent solves the fake task
    ok = next(m for m in man if m["success"])
    assert ok["steps"] == 6 and dict(written)[ok["file"]] == 7  # clip ends one frame after the success step
    assert (tmp_path / "videos" / ok["small"]).exists()
