# Results

Updated 2026-12-26 07:47 UTC. Suite: LIBERO-Object, fixed evaluation seeds.

| Policy | Success rate |
|---|---|
| Released SmolVLA LIBERO model | 77.5% (95% CI 71.2–82.7%) |
| Few-demo SFT (before RL) | 62.5% (95% CI 55.6–68.9%) |
| Few-demo SFT + noise-steering RL (200 rounds) | 73.5% (95% CI 67.0–79.1%) |
| Few-demo SFT + noise-steering RL (more rounds, if GPU time was left) | 63.5% (95% CI 56.6–69.9%) |

## Pipeline log

- 2026-12-19 18:03 UTC: Started dsrl segment 3 on Kaggle (unichron/vla-rl-r2-dsrl-s3, up to 11.0 h).
- 2026-12-19 20:11 UTC: dsrl segment 3 ended at {"iteration": 18, "target_iterations": 400, "last_eval": null}; continuing.
- 2026-12-19 20:11 UTC: Started dsrl segment 4 on Kaggle (unichron/vla-rl-r2-dsrl-s4, up to 11.0 h).
- 2026-12-20 08:41 UTC: dsrl segment 4 ended at {"iteration": 146, "target_iterations": 200, "last_eval": {"iteration": 100, "eval_success": 0.68, "ci95": [0.5833719774632081, 0.7633098918454312]}}; continuing.
- 2026-12-20 08:41 UTC: Started dsrl segment 5 on Kaggle (unichron/vla-rl-r2-dsrl-s5, up to 11.0 h).
- 2026-12-20 15:11 UTC: Finished dsrl: {"iteration": 200, "target_iterations": 200, "last_eval": {"iteration": 100, "eval_success": 0.68, "ci95": [0.5833719774632081, 0.7633098918454312]}}
- 2026-12-20 15:11 UTC: Started final_eval segment 0 on Kaggle (unichron/vla-rl-r2-final-eval-s0, up to 7.0 h).
- 2026-12-20 19:32 UTC: Finished final_eval: {"success_rate": 0.735, "ci95": [0.6698229773344888, 0.7913193998839003]}
- 2026-12-20 19:32 UTC: Started dsrl_more segment 0 on Kaggle (unichron/vla-rl-r2-dsrl-more-s0, up to 11.0 h).
- 2026-12-21 07:12 UTC: dsrl_more segment 0 ended at {"iteration": 348, "target_iterations": 400, "last_eval": {"iteration": 300, "eval_success": 0.66, "ci95": [0.5627754565831095, 0.74538620502457]}}; continuing.
- 2026-12-21 07:12 UTC: dsrl_more stopped at the weekly GPU limit (0.7 h left); keeping its progress.
- 2026-12-21 07:12 UTC: Waiting for GPU quota: 0.7 h left this week, final_eval_more needs 3.8 h. Trying again after 2026-12-26 00:00 UTC.
- 2026-12-26 01:35 UTC: Started final_eval_more segment 0 on Kaggle (unichron/vla-rl-r2-final-eval-more-s0, up to 7.0 h).
- 2026-12-26 07:47 UTC: Finished final_eval_more: {"success_rate": 0.635, "ci95": [0.5663157405897017, 0.6985958378123518]}
- 2026-12-26 07:47 UTC: Started videos segment 0 on Kaggle (unichron/vla-rl-r2-videos-s0, up to 4.0 h).
