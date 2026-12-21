#!/usr/bin/env python
"""Noise-steering RL (DSRL-style) on a frozen SmolVLA in LIBERO, written for one T4.

A small SAC agent picks the starting noise for SmolVLA's flow-matching action expert, one choice
per action chunk. The VLA stays frozen, so memory is just inference plus a few small MLPs.

Examples (run from the repo root):

  # 1) Baseline: the unmodified policy, fixed seeds, 10 episodes per task
  python scripts/train_dsrl.py --policy_path YOUR_HF_USER/smolvla_libero_object_5demo \
      --mode eval_base --episodes_per_task 10 --out outputs/dsrl_base

  # 2) Train (resumes automatically from --out if a checkpoint is there)
  python scripts/train_dsrl.py --policy_path YOUR_HF_USER/smolvla_libero_object_5demo \
      --mode train --iterations 400 --out outputs/dsrl_run1

  # 3) Evaluate the trained agent with the same seeds as the baseline
  python scripts/train_dsrl.py --policy_path YOUR_HF_USER/smolvla_libero_object_5demo \
      --mode eval_agent --episodes_per_task 10 --out outputs/dsrl_run1

Pinned to lerobot==0.7.1: it reuses LeRobot's own env factory, processors and rollout loop, so the
policy sees exactly what it sees in ``lerobot-eval``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vla_rl.sac import SAC, ReplayBuffer, SACConfig  # noqa: E402
from vla_rl.steering import NoiseSteerer, SteerConfig, chunk_transitions  # noqa: E402


def build(args):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import descriptor_features, make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors

    env_cfg = LiberoEnvConfig(task=args.suite, task_ids=args.task_ids)
    policy_cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    policy_cfg.pretrained_path = Path(args.policy_path) if Path(args.policy_path).exists() else args.policy_path
    policy_cfg.device = args.device
    policy_cfg.n_action_steps = args.n_action_steps
    policy_cfg.use_amp = args.amp

    envs = make_env(env_cfg, n_envs=args.n_envs, use_async_envs=args.async_envs)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    first_env = next(e for tasks in envs.values() for e in tasks.values())
    descriptor = getattr(first_env, "descriptor", None)
    if descriptor is not None:
        env_cfg.features = descriptor_features(descriptor)

    rename_map = json.loads(args.rename_map) if args.rename_map else {}
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map=rename_map)
    policy.eval().requires_grad_(False)
    pre, post = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_cfg.pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": rename_map},
        },
    )
    return envs, env_pre, env_post, policy, pre, post


def free_memory() -> None:
    """Collect cycles and hand freed heap back to the OS (glibc keeps it otherwise)."""
    import ctypes
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def mem_stats() -> dict:
    """RAM and GPU memory in GB, logged every iteration so an out-of-memory kill can be traced."""
    out = {}
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        out["ram_avail_gb"] = round(m["MemAvailable"] / 1e6, 2)
        out["rss_gb"] = round(int(next(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmRSS"))) / 1e6, 2)
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        out["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return out


def run_rollout(env, policy, procs, seeds, amp: bool, device: str):
    from lerobot.scripts.lerobot_eval import rollout

    env_pre, env_post, pre, post = procs
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if (amp and device.startswith("cuda")) else nullcontext()
    with torch.no_grad(), ctx:
        return rollout(env, policy, env_pre, env_post, pre, post, seeds=seeds)


def run_rollout_frames(env, policy, procs, seeds, amp: bool, device: str):
    """Like run_rollout, but also keeps the camera image of every step. Returns (out, frames (b, t, h, w, 3), fps)."""
    import gymnasium as gym
    from lerobot.scripts.lerobot_eval import rollout

    frames = []

    def grab(e):
        if isinstance(e, gym.vector.SyncVectorEnv):
            frames.append(np.stack([x.render() for x in e.envs]))
        else:
            frames.append(np.stack(e.call("render")))

    env_pre, env_post, pre, post = procs
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if (amp and device.startswith("cuda")) else nullcontext()
    with torch.no_grad(), ctx:
        out = rollout(env, policy, env_pre, env_post, pre, post, seeds=seeds, render_callback=grab)
    # LIBERO advertises render_fps 80, but it steps at 20 Hz: 20 fps plays the episode in real time.
    return out, np.stack(frames, axis=1), 20


def write_clip(path: Path, frames: np.ndarray, fps: int) -> None:
    from lerobot.utils.io_utils import write_video

    write_video(str(path), list(frames), fps)


def first_done(out) -> list[int]:
    """Index of each sub-env's first done step (the last step if it never finished)."""
    done = out["done"].bool()
    return [int(np.argmax(d.numpy())) if bool(d.any()) else done.shape[1] - 1 for d in done]


def small_frames(frames: np.ndarray, every: int = 3, size: int = 160) -> np.ndarray:
    """Every n-th frame, shrunk to size x size, for the README GIFs."""
    from PIL import Image

    return np.stack([np.asarray(Image.fromarray(f).resize((size, size), Image.BILINEAR)) for f in frames[::every]])


def record(envs, policy, procs, steerer, sac, args) -> None:
    """Replay the evaluation batches listed in --record_spec with rendering on, one MP4 per episode."""
    spec = json.loads(Path(args.record_spec).read_text())
    vids = Path(args.out) / "videos"
    vids.mkdir(parents=True, exist_ok=True)
    manifest_path = vids / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    done_keys = {(m["task"], m["batch_start"], m["steer"]) for m in manifest}
    steerer.record = False
    steerer.cfg.deterministic = True
    env_by_task = {t: e for tasks in envs.values() for t, e in tasks.items()}
    for c in spec["clips"]:
        task, start, steer = c["task"], c["batch_start"], c["steer"]
        if (task, start, steer) in done_keys:
            continue
        if steer == "agent" and sac is None:
            raise RuntimeError("record: an agent clip was requested but there is no trained agent")
        steerer.cfg.mode = "base" if steer == "base" else "agent"
        torch.manual_seed(start)  # base mode samples its noise: make the replay itself repeatable
        steerer.reset_episode()
        seeds = list(range(start, start + args.n_envs))
        out, frames, fps = run_rollout_frames(env_by_task[task], policy, procs, seeds, args.amp, args.device)
        succ = episode_success(out).tolist()
        for i, (seed, ok, d) in enumerate(zip(seeds, succ, first_done(out))):
            clip = frames[i, : min(d + 2, frames.shape[1])]
            name = f"task{task}_seed{seed}_{steer}_{'success' if ok else 'fail'}"
            write_clip(vids / f"{name}.mp4", clip, fps)
            np.savez_compressed(vids / f"{name}.npz", frames=small_frames(clip), fps=fps / 3)
            manifest.append({"task": task, "batch_start": start, "steer": steer, "seed": seed, "success": bool(ok),
                             "steps": d + 1, "file": f"{name}.mp4", "small": f"{name}.npz", "why": c.get("why", [])})
        manifest_path.write_text(json.dumps(manifest, indent=1))
        logging.info("[record] task %d seeds %d-%d %s: %s", task, start, start + args.n_envs - 1, steer, succ)
        del out, frames
        free_memory()


def episode_success(out) -> np.ndarray:
    """Success per sub-env, counting only steps up to that env's first done (later steps are junk)."""
    success, done = out["success"].bool(), out["done"].bool()
    after_done = (done.cumsum(dim=1) - done.long()) > 0
    return (success & ~after_done).any(dim=1).numpy()


def evaluate(envs, policy, procs, steerer, args, tag: str) -> dict:
    """Same seeds for every policy: task t, episode batch i uses seeds args.eval_seed + 1000*t + i*n_envs."""
    steerer.record = False
    steerer.cfg.deterministic = True
    results = {}
    for suite, tasks in envs.items():
        for task_id, env in tasks.items():
            succ, seeds_used = [], []
            n_batches = int(np.ceil(args.episodes_per_task / args.n_envs))
            for i in range(n_batches):
                base = args.eval_seed + 1000 * task_id + i * args.n_envs
                steerer.reset_episode()
                out = run_rollout(env, policy, procs, list(range(base, base + args.n_envs)), args.amp, args.device)
                succ.extend(episode_success(out).tolist())
                seeds_used.extend(range(base, base + args.n_envs))
            succ = succ[: args.episodes_per_task]
            results[f"{suite}/{task_id}"] = {"n": len(succ), "successes": int(sum(succ)),
                                             "episodes": [{"seed": s_, "success": bool(v)} for s_, v in zip(seeds_used, succ)]}
            logging.info("[%s] %s/%d: %d/%d", tag, suite, task_id, sum(succ), len(succ))
    total_s = sum(r["successes"] for r in results.values())
    total_n = sum(r["n"] for r in results.values())
    lo, hi = wilson(total_s, total_n)
    summary = {"tag": tag, "success_rate": total_s / max(total_n, 1), "ci95": [lo, hi], "per_task": results}
    steerer.record = True
    steerer.cfg.deterministic = False
    return summary


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy_path", required=True, help="HF repo id or local dir of a SmolVLA checkpoint")
    p.add_argument("--mode", choices=["train", "eval_base", "eval_agent", "record"], default="train")
    p.add_argument("--record_spec", default=str(Path(__file__).with_name("video_spec.json")),
                   help="record mode: JSON listing the evaluation batches to replay on video")
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--task_ids", type=int, nargs="*", default=None)
    p.add_argument("--out", default="outputs/dsrl")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true", help="fp16 autocast (use on T4; it has no bf16)")
    p.add_argument("--n_envs", type=int, default=4)
    p.add_argument("--async_envs", action="store_true")
    p.add_argument("--n_action_steps", type=int, default=10)
    p.add_argument("--iterations", type=int, default=400, help="one iteration = one batched rollout + updates")
    p.add_argument("--warmup_iterations", type=int, default=20, help="collect with base N(0,1) noise first")
    p.add_argument("--updates_per_iter", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--buffer_size", type=int, default=100_000)
    p.add_argument("--action_scale", type=float, default=1.5)
    p.add_argument("--init_alpha", type=float, default=0.01, help="SAC entropy weight at start (sparse rewards: keep small)")
    p.add_argument("--time_norm", type=float, default=300.0, help="env steps that map to time feature 1.0 (about the episode length)")
    p.add_argument("--rename_map", default="", help='JSON env->policy key map, e.g. \'{"observation.images.image": "observation.images.camera1"}\'')
    p.add_argument("--fill", choices=["zeros", "gaussian"], default="zeros")
    p.add_argument("--eval_every", type=int, default=50)
    p.add_argument("--episodes_per_task", type=int, default=10)
    p.add_argument("--eval_seed", type=int, default=100_000)
    p.add_argument("--train_seed", type=int, default=0)
    p.add_argument("--save_every", type=int, default=3, help="iterations; keep it small for 12-hour sessions")
    p.add_argument("--iters_per_process", type=int, default=0,
                   help="save and exit after this many iterations (0 = no limit); the caller relaunches to resume. "
                        "Host RAM grows about 3 GB per training rollout, so a fresh process keeps it bounded.")
    p.add_argument("--max_hours", type=float, default=11.0, help="stop cleanly before a Kaggle/Colab session ends")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)

    envs, env_pre, env_post, policy, pre, post = build(args)
    procs = (env_pre, env_post, pre, post)
    scfg = SteerConfig(steer_steps=args.n_action_steps, steer_dims=7, fill=args.fill, time_norm=args.time_norm)

    ckpt_path = out / "checkpoint.pt"
    state = {"sac": None, "buffer": None, "iteration": 0, "history": []}
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        logging.info("Resuming from %s at iteration %d", ckpt_path, state["iteration"])

    sac: SAC | None = SAC.from_state_dict_full(state["sac"], args.device) if state["sac"] else None

    def agent_act(feats, deterministic):
        return sac.act(feats.to(args.device), deterministic=deterministic)

    steerer = NoiseSteerer(policy, scfg, agent_act)
    steerer.install()

    if args.mode == "eval_base":
        steerer.cfg.mode = "base"
        summary = evaluate(envs, policy, procs, steerer, args, "base")
        (out / "eval_base.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k] for k in ("success_rate", "ci95")}))
        return

    if args.mode == "record":
        record(envs, policy, procs, steerer, sac, args)
        return

    if args.mode == "eval_agent":
        assert sac is not None, f"No trained agent in {ckpt_path}"
        summary = evaluate(envs, policy, procs, steerer, args, "agent")
        (out / "eval_agent.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: summary[k] for k in ("success_rate", "ci95")}))
        return

    # ---- train ----
    task_list = [(s, t, e) for s, tasks in envs.items() for t, e in tasks.items()]
    buffer = None
    if state["buffer"] is not None and sac is not None:
        buffer = ReplayBuffer(args.buffer_size, sac.obs_dim, sac.act_dim)
        buffer.load_state_dict(state["buffer"])
    t_start = time.time()
    it = state["iteration"]
    history = state["history"]
    done_here = 0

    while it < args.iterations:
        suite, task_id, env = task_list[it % len(task_list)]
        warm = sac is None or it < args.warmup_iterations
        steerer.cfg.mode = "base" if warm else "agent"
        steerer.log.clear()
        steerer.reset_episode()
        seeds = [args.train_seed * 10_000_000 + it * args.n_envs + i for i in range(args.n_envs)]
        out_r = run_rollout(env, policy, procs, seeds, args.amp, args.device)
        trans = chunk_transitions(steerer.log, out_r["success"], out_r["done"], args.n_action_steps)

        if sac is None and steerer.log.feats:
            obs_dim = steerer.log.feats[0].shape[1]
            sac = SAC(obs_dim, scfg.act_dim, SACConfig(action_scale=args.action_scale, init_alpha=args.init_alpha)).to(args.device)
            buffer = ReplayBuffer(args.buffer_size, obs_dim, scfg.act_dim)
            logging.info("Built SAC: obs_dim=%d act_dim=%d", obs_dim, scfg.act_dim)
        if trans is not None:
            buffer.add(trans["obs"], trans["act"], trans["rew"], trans["next_obs"], trans["done"])

        stats = {}
        if buffer is not None and buffer.size >= args.batch_size and it >= args.warmup_iterations // 2:
            for _ in range(args.updates_per_iter):
                stats = sac.update(buffer.sample(args.batch_size, args.device))

        sr = float(episode_success(out_r).mean())
        row = {"iteration": it, "task": f"{suite}/{task_id}", "mode": steerer.cfg.mode, "train_success": sr,
               "buffer": buffer.size if buffer else 0, **mem_stats(), **stats}
        history.append(row)
        logging.info(json.dumps(row))
        it += 1

        if args.eval_every and it % args.eval_every == 0 and it < args.iterations and sac is not None:
            summary = evaluate(envs, policy, procs, steerer, args, f"agent_it{it}")
            history.append({"iteration": it, "eval_success": summary["success_rate"], "ci95": summary["ci95"]})
            (out / f"eval_it{it}.json").write_text(json.dumps(summary, indent=2))

        free_memory()
        done_here += 1
        out_of_time = (time.time() - t_start) / 3600 > args.max_hours
        chunk_done = bool(args.iters_per_process) and done_here >= args.iters_per_process
        if it % args.save_every == 0 or it >= args.iterations or out_of_time or chunk_done:
            tmp = out / "checkpoint.tmp"
            torch.save({"sac": sac.state_dict_full() if sac else None,
                        "buffer": buffer.state_dict() if buffer else None,
                        "iteration": it, "history": history, "args": vars(args)}, tmp)
            tmp.replace(ckpt_path)
            (out / "history.json").write_text(json.dumps(history))
        if out_of_time:
            logging.info("Stopping before the session time limit; rerun the same command to resume.")
            break
        if chunk_done and it < args.iterations:
            logging.info("Saved after %d iterations in this process; exiting so a fresh one resumes.", done_here)
            break

    if it >= args.iterations:
        (out / "train_done.json").write_text(json.dumps({"iterations": it}))


if __name__ == "__main__":
    main()
