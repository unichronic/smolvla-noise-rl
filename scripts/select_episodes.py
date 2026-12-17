#!/usr/bin/env python
"""Pick N demo episodes per task of one LIBERO suite from the lerobot/libero dataset.

Prints a JSON list of episode indices, ready for ``lerobot-train --dataset.episodes=...``.
The choice is deterministic (sorted indices, then a seeded shuffle), so runs are repeatable.

  python scripts/select_episodes.py --suite libero_object --per_task 5 > episodes.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys


def suite_task_languages(suite: str) -> list[str]:
    from libero.libero import benchmark

    s = benchmark.get_benchmark_dict()[suite]()
    return [s.get_task(i).language for i in range(s.n_tasks)]


def norm(t: str) -> str:
    return " ".join(t.lower().replace("_", " ").split())


def select(episode_tasks: dict[int, list[str]], languages: list[str], per_task: int, seed: int) -> dict[str, list[int]]:
    """episode_tasks: episode index -> task strings. Returns task language -> chosen episode indices."""
    wanted = {norm(t): t for t in languages}
    by_task: dict[str, list[int]] = {t: [] for t in languages}
    for ep, tasks in sorted(episode_tasks.items()):
        for t in tasks:
            if norm(t) in wanted:
                by_task[wanted[norm(t)]].append(ep)
                break
    rng = random.Random(seed)
    out = {}
    for t, eps in by_task.items():
        eps = sorted(eps)
        rng.shuffle(eps)
        out[t] = sorted(eps[:per_task])
    return out


def task_names_by_index(meta) -> dict[int, str]:
    """meta.tasks is a DataFrame (task string index, task_index column) in v3, a dict in v2.x."""
    t = meta.tasks
    if hasattr(t, "reset_index"):
        df = t.reset_index()
        name_col = "task" if "task" in df.columns else df.columns[0]
        return {int(r["task_index"]): str(r[name_col]) for _, r in df.iterrows()}
    return {int(k): str(v) for k, v in dict(t).items()}


def load_episode_tasks(meta, repo_id: str) -> dict[int, list[str]]:
    """Episode index -> task strings, whichever way this dataset version stores it."""
    eps = meta.episodes
    cols = list(getattr(eps, "column_names", None) or (eps[0].keys() if len(eps) else []))
    print(f"episodes metadata columns: {cols}", file=sys.stderr)
    if "tasks" in cols:
        return {int(r["episode_index"]): list(r["tasks"]) for r in eps}
    names = task_names_by_index(meta)
    if "task_index" in cols:
        return {int(r["episode_index"]): [names[int(r["task_index"])]] for r in eps}
    # Fall back to the frame table: every frame carries episode_index and task_index.
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, download_videos=False)
    frames = ds.hf_dataset.select_columns(["episode_index", "task_index"]).with_format("numpy")[:]
    out: dict[int, list[str]] = {}
    for e, ti in zip(frames["episode_index"].tolist(), frames["task_index"].tolist()):
        out.setdefault(int(e), [names[int(ti)]])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_id", default="lerobot/libero")
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--per_task", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--details", default="", help="optional path for a JSON file with the choice per task")
    args = p.parse_args()

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(args.repo_id)
    meta.ensure_readable()
    episode_tasks = load_episode_tasks(meta, args.repo_id)
    chosen = select(episode_tasks, suite_task_languages(args.suite), args.per_task, args.seed)
    missing = [t for t, eps in chosen.items() if len(eps) < args.per_task]
    if missing:
        print(f"warning: fewer than {args.per_task} episodes for: {missing}", file=sys.stderr)
    if args.details:
        with open(args.details, "w") as f:
            json.dump(chosen, f, indent=2)
    print(json.dumps(sorted(ep for eps in chosen.values() for ep in eps)))


if __name__ == "__main__":
    main()
