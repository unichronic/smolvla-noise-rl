#!/usr/bin/env python
"""Per-task and per-episode comparison of the evaluated policies, from the JSON files in results/.

Writes results/analysis.json (all numbers used in docs/RESULTS.md) and results/per_task.svg.
Needs only the standard library, so it runs in CI and on a laptop.

  python scripts/analyze_results.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

TASKS = ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
         "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]  # LIBERO-Object order
POLICIES = [  # key, label, file (200 episodes each, same seeds)
    ("released", "Released SmolVLA-LIBERO", "baseline/baseline.json"),
    ("sft", "5-demo SFT", "eval_sft/eval_sft.json"),
    ("rl200", "SFT + DSRL, 200 rounds", "final_eval/final_eval.json"),
    ("rl_more", "SFT + DSRL, more rounds", "final_eval_more/final_eval_more.json"),
]
CHECKPOINTS = [("rl100", "dsrl/eval_it100.json"), ("rl300", "dsrl_more/eval_it300.json")]  # 10 episodes per task


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def outcomes(path: Path) -> dict[int, dict[int, bool]]:
    """task id -> seed -> success."""
    d = json.loads(path.read_text())
    return {int(t.split("/")[1]): {e["seed"]: bool(e["success"]) for e in v["episodes"]} for t, v in d["per_task"].items()}


def main() -> None:
    pol = {k: outcomes(RES / f) for k, _, f in POLICIES if (RES / f).exists()}
    labels = {k: lab for k, lab, _ in POLICIES}
    out: dict = {"policies": {}, "per_task": [], "paired": {}, "checkpoints_same_seeds": {}}

    for k, o in pol.items():
        s = sum(sum(v.values()) for v in o.values())
        n = sum(len(v) for v in o.values())
        out["policies"][k] = {"label": labels[k], "successes": s, "n": n, "rate": s / n, "ci95": wilson(s, n)}

    for t in range(len(TASKS)):
        row = {"task": t, "name": TASKS[t]}
        for k, o in pol.items():
            row[k] = sum(o[t].values())
        if "sft" in pol and "rl200" in pol:
            seeds = pol["sft"][t]
            row["fixed_by_rl"] = sum(pol["rl200"][t][s] and not seeds[s] for s in seeds)
            row["broken_by_rl"] = sum(seeds[s] and not pol["rl200"][t][s] for s in seeds)
            row["failed_by_all"] = sum(not any(pol[k][t][s] for k in pol) for s in seeds)
        out["per_task"].append(row)

    for a, b in [("sft", "rl200"), ("sft", "rl_more"), ("rl200", "released")]:
        if a in pol and b in pol:
            only_a = sum(pol[a][t][s] and not pol[b][t][s] for t in pol[a] for s in pol[a][t])
            only_b = sum(pol[b][t][s] and not pol[a][t][s] for t in pol[a] for s in pol[a][t])
            out["paired"][f"{a}_vs_{b}"] = {f"only_{a}": only_a, f"only_{b}": only_b,
                                            "mcnemar_p": mcnemar_exact(only_a, only_b)}

    # The in-training checks use the first 10 seeds of each task: compare every policy on exactly those.
    sub = {}
    for k, f in CHECKPOINTS:
        if (RES / f).exists():
            sub[k] = outcomes(RES / f)
    if sub:
        seeds = {t: set(v) for t, v in next(iter(sub.values())).items()}
        for k, o in {**pol, **sub}.items():
            out["checkpoints_same_seeds"][k] = sum(o[t][s] for t in seeds for s in seeds[t])
        out["checkpoints_same_seeds"]["n"] = sum(len(v) for v in seeds.values())

    (RES / "analysis.json").write_text(json.dumps(out, indent=2))
    (RES / "per_task.svg").write_text(svg(out["per_task"], [k for k in ("released", "sft", "rl200", "rl_more") if k in pol], labels))
    print(json.dumps({k: round(v["rate"], 3) for k, v in out["policies"].items()}))


def svg(rows: list[dict], keys: list[str], labels: dict) -> str:
    colors = {"released": "#9aa0a6", "sft": "#e8a33d", "rl200": "#2f7ed8", "rl_more": "#1b4f8a"}
    W, H, left, top, bottom = 860, 340, 50, 40, 90
    gw = (W - left - 20) / len(rows)
    bw = gw * 0.8 / len(keys)
    ph = H - top - bottom
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="11">',
             f'<rect width="{W}" height="{H}" fill="white"/>',
             f'<text x="{left}" y="18" font-size="13">Successes out of 20 per LIBERO-Object task (same seeds for every policy)</text>']
    for v in (0, 5, 10, 15, 20):
        y = top + ph * (1 - v / 20)
        parts.append(f'<line x1="{left}" x2="{W - 20}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    for i, r in enumerate(rows):
        x0 = left + i * gw + gw * 0.1
        for j, k in enumerate(keys):
            h = ph * r[k] / 20
            parts.append(f'<rect x="{x0 + j * bw:.1f}" y="{top + ph - h:.1f}" width="{bw - 1:.1f}" height="{h:.1f}" '
                         f'fill="{colors[k]}"><title>{labels[k]}: {r[k]}/20</title></rect>')
        cx = left + i * gw + gw / 2
        parts.append(f'<text x="{cx:.1f}" y="{top + ph + 14}" text-anchor="middle">{i}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{top + ph + 27}" text-anchor="middle" font-size="9" fill="#555">{r["name"]}</text>')
    lx = left
    for k in keys:
        parts.append(f'<rect x="{lx}" y="{H - 30}" width="12" height="12" fill="{colors[k]}"/>')
        parts.append(f'<text x="{lx + 16}" y="{H - 20}">{labels[k]}</text>')
        lx += 30 + 7 * len(labels[k])
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    main()
