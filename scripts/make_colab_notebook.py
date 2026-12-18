#!/usr/bin/env python
"""Build colab/run_stage_on_colab.ipynb: pipeline/colab_runner.py with the current repo bundled in.

  python scripts/make_colab_notebook.py [--user unichron] [--out colab/run_stage_on_colab.ipynb]

Rebuild it after changing the code, so the notebook runs the same code as the Kaggle kernels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))

import orchestrator  # noqa: E402

INTRO = """# Run a pipeline stage on Colab's free GPU

Use this when the weekly Kaggle GPU time has run out. It runs one scoring stage (`eval_sft` by default) and
sends the results back to the pipeline, which marks the stage done on its next check.

**Before you run it (once):**
1. **Runtime > Change runtime type > T4 GPU**, then Save.
2. Open the key icon (Secrets) in the left sidebar and add a secret named `KAGGLE_API_TOKEN` with your
   Kaggle API token (Kaggle > Settings > API). Turn on **Notebook access** for it. If you use the older
   kaggle.json key instead, name the secret `KAGGLE_KEY`.

**Then:** Runtime > Run all, and keep this tab open until the last line says *Uploaded*. Scoring takes about
3 hours.
"""

CONFIG = """# Which stage to run: "eval_sft" (score the fine-tuned model) or "final_eval" (after the RL stage).
STAGE = "eval_sft"
# Colab can end a free session early. If that happens, nothing is sent back: run the notebook again.
DEADLINE_HOURS = 8.0
"""


def cell(kind: str, text: str) -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", default="unichron", help="Kaggle user name that owns the pipeline's kernels")
    p.add_argument("--out", default=str(ROOT / "colab" / "run_stage_on_colab.ipynb"))
    args = p.parse_args()
    cfg = json.loads((ROOT / "pipeline" / "config.json").read_text())
    runner = (ROOT / "pipeline" / "colab_runner.py").read_text()
    runner = (runner.replace("__BUNDLE__", orchestrator.bundle_b64())
              .replace("__KAGGLE_USER__", args.user)
              .replace("__KERNEL_PREFIX__", cfg["kernel_prefix"]))
    nb = {
        "cells": [cell("markdown", INTRO), cell("code", CONFIG), cell("code", runner),
                  cell("code", "run(STAGE, DEADLINE_HOURS)\n")],
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
