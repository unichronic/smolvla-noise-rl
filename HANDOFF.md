# Handoff

Notes for whoever picks this up next (including a fresh session with GitHub access).

## Rules for this repo

- **No Claude attribution anywhere.** No `Co-Authored-By: Claude` trailers, no "Generated with Claude Code" lines in commits, PRs or files. Commits are authored as Shuvam only (use his GitHub noreply email from `gh api user`). Shuvam asked for this on Dec 17, 2026.
- The repo is **private**. Suggested name: `smolvla-noise-rl` (confirm with Shuvam before creating).
- Workflow commits are made by `github-actions[bot]`, which is fine.

## Done

- `vla_rl/` noise-steering RL (SAC over SmolVLA's starting noise), `scripts/train_dsrl.py`, `scripts/select_episodes.py`.
- `pipeline/`: `run_stage.py` (stages smoke, baseline, sft, eval_sft, dsrl, final_eval), `kaggle_entry.py` (runs inside Kaggle, bundles the repo, sets up Python 3.12), `orchestrator.py` (state machine run by GitHub Actions), `config.json`.
- `.github/workflows/pipeline.yml` (hourly + manual) and `tests.yml` (CPU tests).
- 11 CPU tests pass: steering hook, transitions, SAC learns, checkpoint/resume, end-to-end training on a fake env, orchestrator with a fake Kaggle (resume chain, dependencies, retry, pause, quota wait), kernel bundle.

## Not verified yet (the first `smoke` run on Kaggle answers these)

- huggingface.co and download.pytorch.org were blocked from the build sandbox, so nothing has run against the real SmolVLA, LIBERO or a GPU.
- Kaggle details taken from the kaggle CLI 2.2.5 source but untested live: `--accelerator NvidiaTeslaT4`, `kernel_sources` mounting a private kernel's output from the same account, the output download filter, `quota_view`.
- Whether Kaggle's Python is ≥ 3.12 (otherwise the entry makes a uv venv and picks a torch build from the driver's CUDA version).
- SFT camera mapping: `config.json` maps the env's `observation.images.image/image2` to `camera1/camera2` with one empty camera. `results/smoke/smoke.json` prints `smolvla_base`'s real input features; fix `sft.rename_map` if they differ.
- SFT speed on a T4 (20k steps at batch 16 may need 2–3 segments) and DSRL speed (400 iterations).

## Next

1. Create the private repo, push this folder as the initial commit (authored as Shuvam, no trailers).
2. Shuvam adds secrets `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN`.
3. Run the `pipeline` workflow with `start --stages smoke`, read `results/smoke/`, fix anything, then `start` for the full run.
4. After results: failure analysis (per-episode seeds are in the eval JSONs; add video rendering of failed seeds), and optionally LIBERO-Plus robustness.
