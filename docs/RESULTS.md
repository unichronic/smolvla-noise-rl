# Results and failure analysis

Suite: LIBERO-Object (10 pick-and-place tasks), simulated. Every policy below was scored on the **same 200 episodes**: 20 fixed seeds per task, seed = `eval_seed + 1000·task + i`. Numbers come from `results/*/…json` and are recomputed by `python3 scripts/analyze_results.py`, which also writes `results/analysis.json` and the chart below.

## Headline

| Policy | Successes | Rate | 95% CI (Wilson) |
|---|---|---|---|
| Released `HuggingFaceVLA/smolvla_libero` (full LIBERO data) | 155 / 200 | 77.5% | 71.2–82.7% |
| `smolvla_base` fine-tuned on 5 demos per task (SFT) | 125 / 200 | 62.5% | 55.6–68.9% |
| SFT + noise-steering RL, 200 rounds | 147 / 200 | **73.5%** | 67.0–79.1% |
| SFT + noise-steering RL, 348 rounds | scored after the weekly GPU reset (2026-12-26) | | |

RL changed no VLA weight. A 70-number SAC policy chose the starting noise for each action chunk, and that alone took the 5-demo policy from 62.5% to 73.5%.

**Is the gain real?** The episodes are paired (same seeds), so the right test is McNemar on the episodes where the two policies disagree:

- SFT vs SFT+RL: 30 episodes only RL solved, 8 only SFT solved. Exact McNemar p = 0.0005. The improvement is significant.
- SFT+RL vs released model: 30 only RL solved, 38 only the released model solved, p = 0.40. The gap that's left is not significant at this sample size.

The released model is not a like-for-like baseline: it was trained on all LIBERO demos, while the SFT policy saw 5 per task. It's there as a ceiling, not a competitor.

## Per task

![Per-task successes](../results/per_task.svg)

| # | Task (pick up the … and place it in the basket) | Released | SFT | SFT+RL | Fixed by RL | Broken by RL | Failed by all three |
|---|---|---|---|---|---|---|---|
| 0 | alphabet soup | 16 | 20 | 19 | 0 | 1 | 0 |
| 1 | cream cheese | 17 | 14 | 19 | 6 | 1 | 0 |
| 2 | salad dressing | 19 | 7 | 17 | 10 | 0 | 0 |
| 3 | bbq sauce | 15 | 1 | 5 | 4 | 0 | 5 |
| 4 | ketchup | 13 | 16 | 15 | 1 | 2 | 1 |
| 5 | tomato sauce | 16 | 10 | 14 | 4 | 0 | 1 |
| 6 | butter | 17 | 18 | 18 | 1 | 1 | 0 |
| 7 | milk | 9 | 8 | 8 | 2 | 2 | 4 |
| 8 | chocolate pudding | 17 | 19 | 20 | 1 | 0 | 0 |
| 9 | orange juice | 16 | 12 | 12 | 1 | 1 | 1 |

Out of 20 per task. "Fixed" = SFT failed and SFT+RL succeeded on that seed; "broken" = the reverse.

## Failure analysis

**Where RL helped.** The gain is concentrated: salad dressing (7 → 17) and cream cheese (14 → 19) account for 15 of the net gain of 22 episodes. Both are tasks where the SFT policy already succeeded some of the time, so the right behaviour was reachable from some starting noise and the agent learned to pick it. That's what noise steering can and can't do: it chooses among behaviours the frozen VLA already produces; it can't teach a new one.

**Where it didn't.** Two tasks stay weak for every policy:

- **bbq sauce (task 3):** the SFT policy solves 1 of 20. RL lifts it to 5, the released model reaches 15. With 5 demos the base behaviour is almost never right, so there is little for the noise to select. 5 of these 20 seeds are failed by all three policies.
- **milk (task 7):** hard for everyone, the released model included (9/20). RL fixed 2 seeds and broke 2. 4 seeds fail for all three, which points at the scene layouts themselves (object placement or grasp difficulty) rather than at the RL.

In total **12 of 200 setups are failed by all three policies**, 9 of them on tasks 3 and 7. These are the first episodes to replay and inspect (see Limitations).

**What RL broke.** 8 episodes that SFT solved, RL failed, spread thinly over 6 tasks (at most 2 per task). No task got systematically worse at 200 rounds.

**Does the SFT policy's ceiling cap RL?** Mostly yes. Where SFT already succeeds a fair share of the time, RL usually gets close to the released model (salad dressing, cream cheese, tomato sauce), with orange juice the exception (12 → 12). Where SFT is near 0% (bbq sauce), RL recovers only a little. A stronger SFT start (more demos) should raise the RL result too; that's the obvious next experiment.

## More rounds is not monotonically better

The training loop scores the agent on the first 10 seeds of each task (100 episodes) every 100 rounds. Comparing every policy on exactly those 100 episodes:

| Policy | Successes / 100 |
|---|---|
| Released model | 79 |
| SFT | 58 |
| SFT+RL, 100 rounds | 68 |
| SFT+RL, 200 rounds | **74** |
| SFT+RL, 300 rounds | 66 |

Per task on those seeds, the drop from 200 to 300 rounds comes mostly from tomato sauce (7 → 3), bbq sauce (3 → 0) and milk (3 → 0), while salad dressing improved (8 → 10). Over the same stretch the critic loss rose from about 0.02 to 0.046. The likely story is that the critic got less reliable on the hard, rarely-successful tasks and the actor followed it there. 100 episodes is a small sample (the 74 vs 66 gap alone isn't significant), so the full 200-episode score of the 348-round agent is the real check; it runs automatically after the weekly GPU quota resets on 2026-12-26.

One more thing worth flagging: the **training** rollouts (which sample the actor's noise) and the **deterministic** checks (which use the actor's mean) disagree on tomato sauce. After round 200 the training rollouts on that task succeed 97% of the time, while the deterministic check at 300 rounds solves 3/10. Scoring with sampled noise, or keeping the best checkpoint by a held-out check, are cheap fixes to try.

## Training notes

- Training success per 50-round block: 0.61, 0.59, 0.63, 0.68, 0.70, 0.69, 0.66 (rounds 0–348). The first 20 rounds use the VLA's own random noise to fill the replay buffer.
- The run hit a host-memory leak in the rollout path (about 3 GB of RAM per round until the 30 GB Kaggle VM was killed). The trainer now saves and restarts its process every 5 rounds, which kept memory under about 24 GB. The root cause is still open.
- Compute: everything ran on free Kaggle T4s, started and resumed by GitHub Actions across 12-hour session limits and the weekly GPU quota. Reaching 200 rounds took about 26 hours of kernel time, part of it lost while the memory crash was diagnosed; each 200-episode evaluation takes about 4 hours.

## Why 5 demos

The fine-tune used 5 demos per task from the public `lerobot/libero` dataset, chosen by a seeded shuffle (the exact episodes are in `results/sft/sft_episodes.json`). A deliberately weaker starting policy leaves room for RL to show an effect; with the full dataset the base model is already near the ceiling and a gain would be hard to measure in 200 episodes.

## Limitations

- **Outcomes only.** Each episode records success or failure, not video, step count or a failure type. The failure analysis above is per seed and per task; it can't yet say *why* an episode failed (missed grasp, dropped object, timeout). The `videos` stage, queued after the 348-round score, replays the 12 all-fail seeds on camera so the failures can be classified by eye.
- **One suite, one RL seed.** Only LIBERO-Object, and one RL training run. Run-to-run variance of the RL itself isn't measured.
- **One SFT size.** Only 5 demos per task. How the RL gain changes with the SFT policy's strength is untested.
- **Simulation only.**
