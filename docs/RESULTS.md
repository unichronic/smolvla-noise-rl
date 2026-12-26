# Results and failure analysis

Suite: LIBERO-Object (10 pick-and-place tasks), simulated. Every policy below was scored on the **same 200 episodes**: 20 fixed seeds per task, seed = `eval_seed + 1000·task + i`. Numbers come from `results/*/…json` and are recomputed by `python3 scripts/analyze_results.py`, which also writes `results/analysis.json` and the chart below.

## Headline

| Policy | Successes | Rate | 95% CI (Wilson) |
|---|---|---|---|
| Released `HuggingFaceVLA/smolvla_libero` (full LIBERO data) | 155 / 200 | 77.5% | 71.2–82.7% |
| `smolvla_base` fine-tuned on 5 demos per task (SFT) | 125 / 200 | 62.5% | 55.6–68.9% |
| SFT + noise-steering RL, 200 rounds | 147 / 200 | **73.5%** | 67.0–79.1% |
| SFT + noise-steering RL, 348 rounds | 127 / 200 | 63.5% | 56.6–69.9% |

RL changed no VLA weight. A 70-number SAC policy chose the starting noise for each action chunk, and that alone took the 5-demo policy from 62.5% to 73.5%. Training past 200 rounds undid the gain: at 348 rounds the agent is back to 63.5%.

![The same scene with the fine-tune alone (left) and with the RL agent choosing the noise (right)](../results/videos/contrast.gif)

*Same scene and seed, salad dressing task. Left: the 5-demo fine-tune alone. Right: the same frozen model with the 200-round agent choosing its noise.*

**Is the gain real?** The episodes are paired (same seeds), so the right test is McNemar on the episodes where the two policies disagree:

- SFT vs SFT+RL: 30 episodes only RL solved, 8 only SFT solved. Exact McNemar p = 0.0005. The improvement is significant.
- SFT+RL vs released model: 30 only RL solved, 38 only the released model solved, p = 0.40. The gap that's left is not significant at this sample size.
- 200 rounds vs 348 rounds: 35 only the 200-round agent solved, 15 only the 348-round agent solved, p = 0.007. The longer run is significantly worse.
- SFT vs 348 rounds: 27 vs 29, p = 0.89. By 348 rounds, nothing is left of the improvement.

The released model is not a like-for-like baseline: it was trained on all LIBERO demos, while the SFT policy saw 5 per task. It's there as a ceiling, not a competitor.

## Per task

![Per-task successes](../results/per_task.svg)

| # | Task (pick up the … and place it in the basket) | Released | SFT | SFT+RL 200 | SFT+RL 348 | Fixed by RL 200 | Broken by RL 200 | Failed by all three |
|---|---|---|---|---|---|---|---|---|
| 0 | alphabet soup | 16 | 20 | 19 | 18 | 0 | 1 | 0 |
| 1 | cream cheese | 17 | 14 | 19 | 11 | 6 | 1 | 0 |
| 2 | salad dressing | 19 | 7 | 17 | 19 | 10 | 0 | 0 |
| 3 | bbq sauce | 15 | 1 | 5 | 1 | 4 | 0 | 5 |
| 4 | ketchup | 13 | 16 | 15 | 18 | 1 | 2 | 1 |
| 5 | tomato sauce | 16 | 10 | 14 | 10 | 4 | 0 | 1 |
| 6 | butter | 17 | 18 | 18 | 18 | 1 | 1 | 0 |
| 7 | milk | 9 | 8 | 8 | 0 | 2 | 2 | 4 |
| 8 | chocolate pudding | 17 | 19 | 20 | 20 | 1 | 0 | 0 |
| 9 | orange juice | 16 | 12 | 12 | 12 | 1 | 1 | 1 |

Out of 20 per task. "Fixed" = SFT failed and the 200-round agent succeeded on that seed; "broken" = the reverse. "Failed by all three" counts the released model, SFT and the 200-round agent.

## Failure analysis

**Where RL helped.** The gain is concentrated: salad dressing (7 → 17) and cream cheese (14 → 19) account for 15 of the net gain of 22 episodes. Both are tasks where the SFT policy already succeeded some of the time, so the right behaviour was reachable from some starting noise and the agent learned to pick it. That's what noise steering can and can't do: it chooses among behaviours the frozen VLA already produces; it can't teach a new one.

**Where it didn't.** Two tasks stay weak for every policy:

- **bbq sauce (task 3):** the SFT policy solves 1 of 20. RL lifts it to 5, the released model reaches 15. With 5 demos the base behaviour is almost never right, so there is little for the noise to select. 5 of these 20 seeds are failed by all three policies.
- **milk (task 7):** hard for everyone, the released model included (9/20). RL fixed 2 seeds and broke 2. 4 seeds fail for all three, which points at the scene layouts themselves (object placement or grasp difficulty) rather than at the RL.

In total **12 of 200 setups are failed by all three policies**, 9 of them on tasks 3 and 7. They were replayed on video; see below.

**What RL broke.** 8 episodes that SFT solved, RL failed, spread thinly over 6 tasks (at most 2 per task). No task got systematically worse at 200 rounds.

**Does the SFT policy's ceiling cap RL?** Mostly yes. Where SFT already succeeds a fair share of the time, RL usually gets close to the released model (salad dressing, cream cheese, tomato sauce), with orange juice the exception (12 → 12). Where SFT is near 0% (bbq sauce), RL recovers only a little. A stronger SFT start (more demos) should raise the RL result too; that's the obvious next experiment.

## What the failures look like

The `videos` stage replayed 56 evaluation episodes on camera with the 200-round agent: the 12 setups every policy fails, a salad dressing batch with and without RL, and some successes. MP4s and `manifest.json` are in [`results/videos/`](../results/videos/).

![Four setups that every policy fails](../results/videos/shared_failures.gif)

**Every failure is a timeout.** All 29 failed replays run to the 280-step limit; none ends early. LIBERO only ends an episode on success, so the policy never gives up. It just stops making progress.

**The usual failure is a missed grasp with no retry.** I looked through the 10 shared-failure replays that failed again. In all 10 the arm goes down to the objects and comes back up without the target. In at least 3 (one bbq sauce, two milk) the grasp knocks the object over. Then the policy carries on as if it held the object: it moves the empty gripper over the basket and hovers there until time runs out. It never goes back for a second try.

That fits how the data was made. The 5 demos per task are clean, successful human demonstrations, so the fine-tune never saw a missed grasp or a recovery from one. Noise steering can only choose among behaviours the model already has, so it can make the first grasp land more often (salad dressing) but can't add a retry. Milk is a tall, light carton that tips easily, and bbq sauce is a bottle in a tight cluster of other bottles: both make the first grasp less forgiving, which is where these two tasks lose.

**Fixes this points to:** demos that include recoveries, or a few dozen more demos for the two hard objects; a reward that pays for a successful grasp, not only for the final placement, so RL gets a signal on these tasks before the episode ends; and an episode-level retry (lift, move back, try again) as a behaviour the model can be steered towards once it exists in the data.

**Replays don't always repeat.** The agent is deterministic and the seeds were the same, yet 9 of the 52 replayed agent episodes came out differently from the scored run: 4 failures now succeeded and 5 successes now failed. Two of the 12 "every policy fails" setups succeeded on replay. The likely source is floating-point nondeterminism on the GPU, which nudges an action slightly and changes how a marginal grasp ends. So a single episode's outcome is noisy (about 1 in 6 flips here) even though the totals are stable. The per-seed "fixed" and "broken" counts above carry that noise; the 200-episode rates and the paired tests, which count many episodes, are what to rely on.

## More rounds is not monotonically better

The training loop scores the agent on the first 10 seeds of each task (100 episodes) every 100 rounds. Comparing every policy on exactly those 100 episodes:

| Policy | Successes / 100 |
|---|---|
| Released model | 79 |
| SFT | 58 |
| SFT+RL, 100 rounds | 68 |
| SFT+RL, 200 rounds | **74** |
| SFT+RL, 300 rounds | 66 |

Per task on those seeds, the drop from 200 to 300 rounds comes mostly from tomato sauce (7 → 3), bbq sauce (3 → 0) and milk (3 → 0), while salad dressing improved (8 → 10). Over the same stretch the critic loss rose from about 0.02 to 0.046. The likely story is that the critic got less reliable on the hard, rarely-successful tasks and the actor followed it there. 100 episodes is a small sample (the 74 vs 66 gap alone isn't significant), so the full 200-episode score of the 348-round agent was the real check, and it confirmed the drop: **63.5% at 348 rounds against 73.5% at 200** (paired p = 0.007). Per task, the longer run kept improving where the agent was already good (salad dressing 17 → 19, ketchup 15 → 18) and collapsed where successes are rare (milk 8 → 0, cream cheese 19 → 11, bbq sauce 5 → 1). With a sparse reward, the replay buffer holds few successes from the hard tasks, so later updates are driven by the easy ones. Keeping the checkpoint with the best held-out score, or sampling tasks in proportion to how rarely they succeed, would guard against this.

One more thing worth flagging: the **training** rollouts (which sample the actor's noise) and the **deterministic** checks (which use the actor's mean) disagree on tomato sauce. After round 200 the training rollouts on that task succeed 97% of the time, while the deterministic check at 300 rounds solves 3/10. Scoring with sampled noise, or keeping the best checkpoint by a held-out check, are cheap fixes to try.

## Training notes

- Training success per 50-round block: 0.61, 0.59, 0.63, 0.68, 0.70, 0.69, 0.66 (rounds 0–348). The first 20 rounds use the VLA's own random noise to fill the replay buffer.
- The run hit a host-memory leak in the rollout path (about 3 GB of RAM per round until the 30 GB Kaggle VM was killed). The trainer now saves and restarts its process every 5 rounds, which kept memory under about 24 GB. The root cause is still open.
- Compute: everything ran on free Kaggle T4s, started and resumed by GitHub Actions across 12-hour session limits and the weekly GPU quota. Reaching 200 rounds took about 26 hours of kernel time, part of it lost while the memory crash was diagnosed; each 200-episode evaluation takes about 4 hours.

## Why 5 demos

The fine-tune used 5 demos per task from the public `lerobot/libero` dataset, chosen by a seeded shuffle (the exact episodes are in `results/sft/sft_episodes.json`). A deliberately weaker starting policy leaves room for RL to show an effect; with the full dataset the base model is already near the ceiling and a gain would be hard to measure in 200 episodes.

## Limitations

- **Failure types by eye.** The failure modes above come from looking at 10 replays, not from an automatic label on all 200 episodes, and per-episode outcomes are noisy (see "Replays don't always repeat").
- **One suite, one RL seed.** Only LIBERO-Object, and one RL training run. Run-to-run variance of the RL itself isn't measured.
- **One SFT size.** Only 5 demos per task. How the RL gain changes with the SFT policy's strength is untested.
- **Simulation only.**
