# Results

Updated 2026-12-20 22:43 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | 62.5% (95% CI 55.6–68.9%) |
| Few-demo SFT + noise-steering RL (200 rounds) | 73.5% (95% CI 67.0–79.1%) |
| Few-demo SFT + noise-steering RL (more rounds, if GPU time was left) | not run yet |

## Pipeline log

- 2026-12-19 12:43 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1-t1, up to 11.0 h).
- 2026-12-19 13:08 UTC: dsrl segment 1 failed (resume requested but no checkpoint.pt in the previous segment); the code changed since it started, so retrying with the new code.
- 2026-12-19 13:08 UTC: Started dsrl segment 1 on Kaggle (unichron/vla-rl-r2-dsrl-s1-t2, up to 11.0 h).
- 2026-12-19 16:54 UTC: dsrl segment 1 ended at {"iteration": 6, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 16:54 UTC: Started dsrl segment 2 on Kaggle (unichron/vla-rl-r2-dsrl-s2, up to 11.0 h).
- 2026-12-19 18:03 UTC: dsrl segment 2 ended at {"iteration": 12, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 18:03 UTC: Started dsrl segment 3 on Kaggle (unichron/vla-rl-r2-dsrl-s3, up to 11.0 h).
- 2026-12-19 20:11 UTC: dsrl segment 3 ended at {"iteration": 18, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 20:11 UTC: Started dsrl segment 4 on Kaggle (unichron/vla-rl-r2-dsrl-s4, up to 11.0 h).
- 2026-12-20 08:41 UTC: dsrl segment 4 ended at {"iteration": 146, "target_iterations": 200, "last_eval": {"iteration": 100, "eval_success": 0.68, "ci95": [0.5833719774632081, 0.7633098918454312]}}; continuing.
- 2026-12-20 08:41 UTC: Started dsrl segment 5 on Kaggle (unichron/vla-rl-r2-dsrl-s5, up to 11.0 h).
- 2026-12-20 15:11 UTC: Finished dsrl: {"iteration": 200, "target_iterations": 200, "last_eval": {"iteration": 100, "eval_success": 0.68, "ci95": [0.5833719774632081, 0.7633098918454312]}}
- 2026-12-20 15:11 UTC: Started final_eval segment 0 on Kaggle (unichron/vla-rl-r2-final-eval-s0, up to 7.0 h).
- 2026-12-20 19:32 UTC: Finished final_eval: {"success_rate": 0.735, "ci95": [0.6698229773344888, 0.7913193998839003]}
- 2026-12-20 19:32 UTC: Started dsrl_more segment 0 on Kaggle (unichron/vla-rl-r2-dsrl-more-s0, up to 11.0 h).
