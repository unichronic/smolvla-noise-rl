#!/usr/bin/env python
"""Pick which evaluation episodes to replay on video, from the saved per-seed outcomes.

Writes scripts/video_spec.json (bundled with the Kaggle kernel). Each entry is one evaluation batch
(n_envs consecutive seeds, exactly as scripts/train_dsrl.py's evaluate() ran it), so the replay sees the
same seeds in the same batch. Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_results import outcomes  # noqa: E402

RES = ROOT / "results"
EVAL_SEED, N_ENVS = 100_000, 4
SUCCESS_TASKS = [0, 8]   # extra batches of tasks that look clean on video
CONTRAST_TASK = 2        # salad dressing: the task RL improved most


def batch_start(task: int, seed: int) -> int:
    return seed - ((seed - EVAL_SEED - 1000 * task) % N_ENVS)


def main() -> None:
    pol = {k: outcomes(RES / f) for k, f in [("released", "baseline/baseline.json"), ("sft", "eval_sft/eval_sft.json"),
                                             ("rl200", "final_eval/final_eval.json")]}
    rl, sft = pol["rl200"], pol["sft"]
    all_fail = sorted((t, s) for t in rl for s in rl[t] if not any(pol[k][t][s] for k in pol))
    clips = {}

    def add(task, start, steer, why):
        key = (task, start, steer)
        clips.setdefault(key, {"task": task, "batch_start": start, "steer": steer, "why": []})["why"].append(why)

    for t, s in all_fail:
        add(t, batch_start(t, s), "agent", f"all_fail:{s}")
    # A batch with the most seeds that SFT failed and RL solved, replayed both ways.
    fixed = [s for s in sft[CONTRAST_TASK] if rl[CONTRAST_TASK][s] and not sft[CONTRAST_TASK][s]]
    starts = {}
    for s in fixed:
        starts.setdefault(batch_start(CONTRAST_TASK, s), []).append(s)
    best = max(sorted(starts), key=lambda b: len(starts[b]))
    for steer in ("base", "agent"):
        add(CONTRAST_TASK, best, steer, "contrast:" + ",".join(map(str, starts[best])))
    for t in SUCCESS_TASKS:
        s = next(s for s in sorted(rl[t]) if rl[t][s])
        add(t, batch_start(t, s), "agent", f"success:{s}")

    spec = {"eval_seed": EVAL_SEED, "n_envs": N_ENVS, "all_fail": [list(x) for x in all_fail],
            "clips": sorted(clips.values(), key=lambda c: (c["task"], c["batch_start"], c["steer"]))}
    (ROOT / "scripts" / "video_spec.json").write_text(json.dumps(spec, indent=1))
    print(f"{len(spec['clips'])} batches, {len(spec['clips']) * N_ENVS} episodes")


if __name__ == "__main__":
    main()
