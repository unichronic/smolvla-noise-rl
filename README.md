# Post-training a VLA with RL on free GPUs

Fine-tune [SmolVLA](https://huggingface.co/lerobot/smolvla_base) (450M) on a few LIBERO demos, then improve it with reinforcement learning, without touching the VLA's weights. Everything runs on free Kaggle T4 GPUs, started and resumed automatically by GitHub Actions.

**Result:** on LIBERO-Object, 200 rounds of noise-steering RL took a 5-demo SmolVLA policy from 62.5% to 73.5% success on the same 200 episodes (paired McNemar p = 0.0005), without changing any VLA weight. The released model trained on all demos scores 77.5%. Training on to 348 rounds dropped it back to 63.5%, so the 200-round agent is the one to keep. In the replayed failures, the robot misses the grasp, carries an empty gripper to the basket and never retries.

![Same scene: the fine-tune alone (left) and with the RL agent choosing the noise (right)](results/videos/contrast.gif)

Full write-up, per-task tables, failure videos and limitations: [`docs/RESULTS.md`](docs/RESULTS.md). Live pipeline status: [`results/SUMMARY.md`](results/SUMMARY.md).

## The idea

SmolVLA turns Gaussian noise into an action chunk with flow matching. Instead of fine-tuning 450M parameters with RL (which needs big GPUs and is unstable), a small SAC agent learns **which starting noise to feed the frozen VLA** for each chunk, given the VLA's own embedding of the scene. This is the noise-steering approach of DSRL (Wagenmaker et al., 2025), adapted to SmolVLA and to a 16 GB T4:

- **Action:** the 10 × 7 noise values that become the executed part of the chunk (70 numbers instead of 50 × 32).
- **Observation:** mean-pooled SmolVLA prefix embeddings, the robot state, and the episode time.
- **Reward:** 1 for the chunk in which the task succeeds, else 0.
- **Cost:** VLA inference plus two small MLPs, so it fits one T4 in fp16.

## Pipeline

| Stage | What it does |
|---|---|
| `smoke` | Checks the GPU, installs, loads models, runs 2 real LIBERO episodes |
| `baseline` | Evaluates the released `HuggingFaceVLA/smolvla_libero` on LIBERO-Object |
| `sft` | Fine-tunes `smolvla_base` on 5 demos per task (a deliberately weaker policy, so RL has room) |
| `eval_sft` | Evaluates the SFT policy with fixed seeds (the "before RL" number) |
| `dsrl` | Trains the noise-steering agent on top of the frozen SFT policy |
| `final_eval` | Same seeds, same episodes, with the agent steering (the "after RL" number) |
| `dsrl_more` | Optional: keeps training toward 400 rounds if GPU time is left |
| `final_eval_more` | Scores the longer-trained agent on the same episodes |
| `videos` | Replays chosen evaluation episodes on video (the shared failures, a before/after-RL pair, successes) and makes GIFs |

Every evaluation uses the same seeds and reports a Wilson 95% confidence interval, so before/after numbers are comparable. Per-episode outcomes are saved for failure analysis.

## How the automation works

```
GitHub Actions (hourly)          Kaggle (free T4, ≤12 h per session)
pipeline/orchestrator.py  ──push──▶  kernel: entry.py (repo bundled in)
        ▲                               └─ pipeline/run_stage.py <stage>
        └──── download status + results ◀── /kaggle/working
```

- Each stage runs as a private Kaggle kernel. Long stages (`sft`, `dsrl`) stop cleanly before the 12-hour limit; the orchestrator starts the next segment, which mounts the previous segment's output and resumes from its checkpoint.
- The orchestrator checks the weekly GPU quota before starting anything and waits for the reset if needed.
- A failed segment is retried once, then the pipeline pauses with the error in `results/SUMMARY.md`.
- No Hugging Face token is needed: models and data are public, and checkpoints move between kernels through Kaggle outputs.

### Setup (once)

1. Add repository secrets: `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` (kaggle.com > Settings > API > Generate New Token).
2. Actions > **pipeline** > Run workflow > command `start`.

After that it runs by itself. `pause`, `resume`, `status` and `start --stages sft,eval_sft` are available from the same menu.

## Repository layout

```
vla_rl/steering.py      hooks SmolVLA's flow sampler; turns rollouts into chunk-level transitions
vla_rl/sac.py           SAC (tanh-squashed actor, twin critics, auto entropy), replay buffer
scripts/train_dsrl.py   train / evaluate the steering agent with LeRobot's own env + rollout code
scripts/select_episodes.py  picks N demos per task from lerobot/libero
scripts/analyze_results.py  per-task tables, paired tests and the chart for docs/RESULTS.md
scripts/make_video_spec.py  picks the episodes to replay on video (writes scripts/video_spec.json)
scripts/make_gifs.py        builds the README GIFs from a recording run
pipeline/               stage runner, Kaggle entry point, orchestrator, config
tests/                  CPU tests with a fake VLA and fake env (no downloads)
```

## Running a stage by hand

On any machine with a GPU and Python ≥ 3.12:

```bash
pip install -r requirements.txt
export MUJOCO_GL=egl
python pipeline/run_stage.py --stage baseline --work outputs/baseline
```

Tests (CPU only): `pip install -r requirements-dev.txt && pytest tests`.

## Design notes

- **Entropy is left out of the critic's target.** With a sparse success reward, the entropy bonus made long failed episodes look better than short successful ones, and the agent learned to fail. The fake-env test caught it.
- **Episode time is an input.** A failed early chunk still leaves time to retry; a failed late one doesn't. Without it the critic can't tell them apart.
- **LeRobot is pinned (0.7.1)** and its own env factory, processors and rollout loop are reused, so the policy sees exactly what `lerobot-eval` gives it.

## Status

Done. Every stage has run: baseline, fine-tune, RL to 200 rounds and on to 348, all evaluations, and the video replays. Results are in [`docs/RESULTS.md`](docs/RESULTS.md).
