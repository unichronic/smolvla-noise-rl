#!/usr/bin/env python
"""Build the README GIFs from a record run (scripts/train_dsrl.py --mode record).

Reads videos/manifest.json and the small *.npz frame stacks next to it, and writes:
  contrast.gif         the same scene with SFT alone and with SFT + RL, side by side
  successes.gif        2 x 2 successes of SFT + RL on different tasks
  shared_failures.gif  2 x 2 scenes that every policy fails
Needs numpy and Pillow only. A GIF is skipped when the replay has nothing to fill it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TASK_NAMES = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup", "tomato sauce", "butter",
              "milk", "chocolate pudding", "orange juice"]


def load(vids: Path, m: dict) -> tuple[np.ndarray, float]:
    z = np.load(vids / m["small"])
    return z["frames"], float(z["fps"])


def label(frames: np.ndarray, text: str) -> np.ndarray:
    out = []
    for f in frames:
        im = Image.fromarray(f)
        d = ImageDraw.Draw(im)
        box = d.textbbox((4, 4), text)
        d.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(0, 0, 0))
        d.text((4, 4), text, fill=(255, 255, 255))
        out.append(np.asarray(im))
    return np.stack(out)


def grid(clips: list[np.ndarray], cols: int) -> np.ndarray:
    """Tile clips (each t, h, w, 3); shorter clips hold their last frame."""
    t = max(len(c) for c in clips)
    clips = [np.concatenate([c, np.repeat(c[-1:], t - len(c), axis=0)]) for c in clips]
    blank = np.zeros_like(clips[0])
    while len(clips) % cols:
        clips.append(blank)
    rows = [np.concatenate(clips[i:i + cols], axis=2) for i in range(0, len(clips), cols)]
    return np.concatenate(rows, axis=1)


def save_gif(path: Path, frames: np.ndarray, fps: float, hold_s: float = 1.0) -> None:
    # A shared 96-colour palette keeps a 2 x 2 GIF under about 2 MB.
    pal = Image.fromarray(np.concatenate(list(frames[:: max(1, len(frames) // 8)]), axis=0)).quantize(colors=96)
    ims = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    ims += [ims[-1]] * int(hold_s * fps)  # pause on the outcome before looping
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)


def outcome(m: dict) -> str:
    return "succeeded" if m["success"] else "failed"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--videos", required=True, help="folder with manifest.json and the .npz files")
    args = p.parse_args()
    vids = Path(args.videos)
    man = json.loads((vids / "manifest.json").read_text())
    made = []

    # 1) Same seed, SFT alone vs SFT + RL: prefer a seed where this replay shows the evaluation's flip.
    by = {(m["seed"], m["steer"]): m for m in man}
    pairs = [(by[(s, "base")], by[(s, "agent")]) for s, st in by if st == "base" and (s, "agent") in by]
    pairs.sort(key=lambda ab: (not (ab[1]["success"] and not ab[0]["success"]), ab[0]["seed"]))
    if pairs:
        a, b = pairs[0]
        (fa, fps), (fb, _) = load(vids, a), load(vids, b)
        g = grid([label(fa, f"SFT only: {outcome(a)}"), label(fb, f"SFT + RL: {outcome(b)}")], cols=2)
        save_gif(vids / "contrast.gif", g, fps)
        made.append({"gif": "contrast.gif", "task": a["task"], "seed": a["seed"], "sft": a["success"], "rl": b["success"]})

    # 2) Successes with RL on different tasks.
    seen, picks = set(), []
    for m in sorted(man, key=lambda m: (m["task"], m["seed"])):
        if m["steer"] == "agent" and m["success"] and m["task"] not in seen:
            seen.add(m["task"])
            picks.append(m)
    if picks:
        picks = picks[:4]
        clips = [label(load(vids, m)[0], f"{TASK_NAMES[m['task']]}: {outcome(m)}") for m in picks]
        save_gif(vids / "successes.gif", grid(clips, cols=2 if len(clips) > 1 else 1), load(vids, picks[0])[1])
        made.append({"gif": "successes.gif", "clips": [(m["task"], m["seed"]) for m in picks]})

    # 3) Scenes that every policy failed in evaluation, spread over tasks.
    wanted = {int(w.split(":")[1]) for m in man for w in m["why"] if w.startswith("all_fail:")}
    fails = [m for m in man if m["steer"] == "agent" and m["seed"] in wanted]
    fails.sort(key=lambda m: (m["seed"] % 1000, m["task"]))
    chosen, tasks = [], set()
    for m in fails:  # one per task first, then fill up
        if m["task"] not in tasks:
            chosen.append(m)
            tasks.add(m["task"])
    chosen += [m for m in fails if m not in chosen]
    chosen = chosen[:4]
    if chosen:
        clips = [label(load(vids, m)[0], f"{TASK_NAMES[m['task']]}: {outcome(m)}") for m in chosen]
        save_gif(vids / "shared_failures.gif", grid(clips, cols=2 if len(clips) > 1 else 1), load(vids, chosen[0])[1])
        made.append({"gif": "shared_failures.gif", "clips": [(m["task"], m["seed"], m["success"]) for m in chosen]})

    (vids / "gifs.json").write_text(json.dumps(made, indent=1))
    print(json.dumps(made))


if __name__ == "__main__":
    main()
